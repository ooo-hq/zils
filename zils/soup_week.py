"""The weekly soup judge: which soup becomes the week's soup (pure functions, ZIL-204).

The nightly rounds keep building a soup (``soup_round``). Once a week the judge takes the last
nightly soup, tries to add the week's best left-out bodies, drops a member the soup is better
without, and compares the result with the current weekly soup. Every score here comes from
``evaluate(members)`` on a sealed set no nightly round draws from, so a pick that was lucky on one
night's items does not carry over.
"""

import datetime
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from zils.soup_round import (
    _EPS,
    HOUSE_RATE,
    MARGIN,
    MAX_MEMBERS,
    SEAT_SHARE,
    _check_rate,
    base_contributions,
)

JOIN = MARGIN  # a left-out body joins if it lifts the soup by this much, as at night
DROP = MARGIN  # a member goes if the soup is this much better without it
TRIES = 2  # left-out bodies tried each week
SEAT_BAR = 0.5  # minimum contribution (points) on the sealed set for a weekly seat
# Weekly seat pay (fractions of the pool's share, before the member's rate): a fresh advancing
# weekly soup pays up to 32% per seat, stepping down by 8 pp each week the soup carries over
# unchanged to the 16% baseline floor. Total weekly seats never exceed SEAT_SHARE (80%), leaving
# NIGHT_SHARE (20%) for nightly joins.
WEEK_SEAT_SCHEDULE = (0.32, 0.24, 0.16)
_WEEK_ID = re.compile(r"^(\d{4})-w(\d{2})$")
CHUNK = 5000  # sealed items graded per hold of the GPU lock, so customer grading takes turns
CAPACITY_TRIES = 120  # GPU-busy retries (one poll apart) before the judge gives up on a chunk
JUDGE_WEEKDAY = 0  # the judge takes the nightly round whose day is a Monday
MAX_STARTS = 5  # starts of one week's judge before the week is skipped (it may give way and resume)
MAX_WEEK_DAYS = 14  # a week's seats are paid this long after its round; then they burn
# The token the upload uses, in the validator's folder, readable by the validator user only. Nothing
# else reads it, so body and model downloads never carry it, and installing it needs no restart.
PUBLISH_TOKEN = "hf-publish-token"
WEEK_FILE = "zils-week.json"  # the published week's public facts, beside its weights (ZIL-206)
WEEKLY_REPOS = {
    "d3-mini": "zils-ai/z3-mini-weekly",
    "d3-lite": "zils-ai/z3-lite-weekly",
    "d3-flash": "zils-ai/z3-flash-weekly",
    "d3": "zils-ai/z3-weekly",
}
TIERS = {"d3-lite": "z3-lite", "d3-mini": "z3-mini", "d3-flash": "z3-flash", "d3": "z3"}


def add_left_out(members, left_out, evaluate, *, margin=JOIN, tries=TRIES, max_members=MAX_MEMBERS):
    """Try to add up to ``tries`` of ``left_out`` (best first) to the soup. Returns (members, trace).

    Each body is tried on the soup as it stands after the tries before it and joins only if the
    soup's score rises by at least ``margin``. A full soup takes no more. Trace rows are
    ``soup_round.greedy``'s: {"try", "score", "best_before", "accepted"}.
    """
    soup, best, trace = tuple(sorted(members)), None, []
    for body in [b for b in left_out if b not in soup][:tries]:
        if len(soup) >= max_members:
            break
        best = evaluate(soup) if best is None else best
        trial = tuple(sorted((*soup, body)))
        score = evaluate(trial)
        accepted = score - best >= margin - _EPS
        trace.append(
            {"try": list(trial), "score": score, "best_before": best, "accepted": accepted}
        )
        if accepted:
            soup, best = trial, score
    return soup, trace


def drop_members(members, evaluate, *, margin=DROP):
    """Drop members the soup is better without. Returns (members, trace).

    Each pass scores the soup without each member and removes the one whose removal helps most,
    if the soup rises by at least ``margin``; it stops at the first pass that removes nothing.
    The last member is never dropped. Trace rows are {"drop", "score", "best_before", "accepted"}.
    """
    soup, trace = tuple(sorted(members)), []
    while len(soup) > 1:
        best = evaluate(soup)
        score, body = max((evaluate(tuple(m for m in soup if m != b)), b) for b in soup)
        accepted = score - best >= margin - _EPS
        trace.append({"drop": body, "score": score, "best_before": best, "accepted": accepted})
        if not accepted:
            break
        soup = tuple(m for m in soup if m != body)
    return soup, trace


def judge(candidate, left_out, evaluate, *, current, bar, stock=None, **settings):
    """The week's soup. ``candidate`` is the last nightly soup, ``left_out`` the week's bodies outside
    it (best first), ``current`` the weekly soup now serving (None in the first week, when ``stock``,
    the release's own score, stands in for it).

    The candidate, after ``add_left_out`` and ``drop_members``, replaces the current soup only if it
    scores at least ``bar`` above it. Returns {"members", "candidate", "score", "current_score",
    "passed", "trace"}; ``members`` is the soup for the coming week (None: the release stays).
    """
    soup, trace = add_left_out(candidate, left_out, evaluate, **settings)
    soup, dropped = drop_members(soup, evaluate)
    score = evaluate(soup)
    current = tuple(sorted(current)) if current else None
    if current is None and stock is None:
        raise ValueError("the first weekly soup needs the stock score")
    current_score = stock if current is None else evaluate(current)
    passed = soup != current and score - current_score >= bar - _EPS
    return {
        "members": soup if passed else current,
        "candidate": soup,
        "score": score,
        "current_score": current_score,
        "passed": passed,
        "trace": trace + dropped,
    }


def left_out(private):
    """The bodies the judge may try: in the last nightly round's pool, outside its soup, and paid
    (a house body is never added by the judge). Best solo score first, ties by hash."""
    members = {m["body_sha256"] for m in private["members"]}
    solo, rates = private["solo"], private["rates"]
    bodies = [b for b in private["pool"] if b not in members and b in solo and rates.get(b, 0) > 0]
    return sorted(bodies, key=lambda b: (-solo[b], b))


class Missing(Exception):
    """A soup the judge needs has sealed items with no cached answer yet."""

    def __init__(self, key, members):
        super().__init__(key)
        self.key, self.members = key, members


def soup_key(members, scope):
    """The prediction-cache key of a soup of ``members``, as ``soup_round.run`` names it."""
    members = tuple(sorted(members))
    if len(members) == 1 and not members[0].startswith("admission-"):
        return f"{members[0][:32]}-{scope}"
    return f"soup-{hashlib.sha256('+'.join(members).encode()).hexdigest()[:32]}-{scope}"


def cached_scores(cases, cache, *, scope, score):
    """``evaluate(members)`` for the judge, from cached answers only: ``score(cases, rows)`` of the
    soup's rows on the sealed ``cases``, or ``Missing`` when any case is not graded yet. The caller
    grades what is missing and asks again, so the GPU is held one model at a time."""
    ids, scores = [c["id"] for c in cases], {}

    def evaluate(members):
        members = tuple(sorted(members))
        if members not in scores:
            key = soup_key(members, scope)
            rows = cache.get(key, ids)
            if len(rows) < len(ids):
                raise Missing(key, members)
            scores[members] = score(cases, [rows[i] for i in ids])
        return scores[members]

    return evaluate


def week_age(week_id, kept_from):
    """Whole ISO weeks elapsed since ``kept_from`` (0 when ``kept_from`` is None or matches
    ``week_id``). Handles year rollovers including 53-week ISO years (2026-w52 -> 2026-w53 ->
    2027-w01). Non-ISO ids with a different ``kept_from`` fall back to the baseline floor."""
    if not kept_from or kept_from == week_id:
        return 0
    m_now, m_from = _WEEK_ID.match(week_id), _WEEK_ID.match(kept_from)
    if not m_now or not m_from:
        return len(WEEK_SEAT_SCHEDULE) - 1
    now_monday = datetime.date.fromisocalendar(int(m_now[1]), int(m_now[2]), 1)
    from_monday = datetime.date.fromisocalendar(int(m_from[1]), int(m_from[2]), 1)
    return max(0, (now_monday - from_monday).days // 7)


def weekly_seat_weights(
    members,
    contributions,
    rates,
    *,
    age=0,
    share=SEAT_SHARE,
    floor=SEAT_BAR,
    schedule=WEEK_SEAT_SCHEDULE,
):
    """Weekly seat pay as fractions of the pool's share.

    Each member whose contribution is at least ``floor`` holds a seat worth
    ``min(cap, share / n_qualified)`` multiplied by its rate, where ``cap`` comes from ``schedule``
    by ``age`` (0 when the weekly soup advanced, 1 after one carried-over week, clamping at the
    last entry). Total weekly pay never exceeds ``share``; empty, unpaid and below-floor seats burn.
    """
    qualified = [m for m in members if contributions[m] >= floor - _EPS]
    if not qualified:
        return {}
    cap = schedule[min(max(age, 0), len(schedule) - 1)]
    base = min(cap, share / len(qualified))
    return {m: base * _check_rate(rates[m]) for m in qualified}


def decide(
    week_id, private, known, weekly, evaluate, *, bar, stock=None, floor=SEAT_BAR, **settings
):
    """The week's record. ``private`` is the last nightly round's private record, ``known`` the
    pool's {body: {"hotkey"}}, ``weekly`` last week's record (None before the first weekly soup).

    A candidate that passes (``judge``) is the new weekly soup: each member's contribution is the
    soup's sealed score minus the score without it, or for a fine-tune (the round's
    ``fine_tunes``) minus the score with its base in its place (``soup_round.base_contributions``),
    and a contribution of at least ``floor`` holds a fresh weekly seat (``weekly_seat_weights``). A
    fine-tune whose base the round could not build is "gated" and holds none. Otherwise last week's
    soup carries over ("kept_from") with its paid seats stepped down by ``WEEK_SEAT_SCHEDULE``;
    with no weekly soup yet, nobody is seated.
    """
    candidate = tuple(sorted(m["body_sha256"] for m in private["members"]))
    current = tuple(m["body_sha256"] for m in weekly["members"]) if weekly else None
    result = judge(
        candidate, left_out(private), evaluate, current=current or None, bar=bar, stock=stock,
        **settings,
    )  # fmt: skip
    record = {
        "week_id": week_id,
        "round_id": private["round_id"],
        "passed": result["passed"],
        "candidate": list(result["candidate"]),
        "score": result["score"],
        "current_score": result["current_score"],
        "trace": result["trace"],
    }
    if not result["passed"]:
        if not weekly:
            return {**record, "members": []}
        kept = {k: weekly[k] for k in ("soup_sha256", "temperature", "gated") if k in weekly}
        kept["kept_from"] = weekly.get("kept_from", weekly["week_id"])
        age = week_age(week_id, kept["kept_from"])
        prev_members = weekly["members"]
        gated = set(weekly.get("gated") or ())
        ids = [m["body_sha256"] for m in prev_members]
        contributions = {m["body_sha256"]: m["contribution"] for m in prev_members}
        eff_rates = {
            m["body_sha256"]: (
                m["rate"]
                if m["seat_weight"] > 0 and m["body_sha256"] not in gated
                else HOUSE_RATE
            )
            for m in prev_members
        }
        seats = weekly_seat_weights(ids, contributions, eff_rates, age=age, floor=floor)
        carried = [{**m, "seat_weight": seats.get(m["body_sha256"], 0.0)} for m in prev_members]
        return {**record, "members": carried, **kept}
    members, rates = result["members"], private["rates"]
    contributions, unscored = base_contributions(
        members, evaluate, private.get("fine_tunes", {}), base_score=evaluate, baseline=stock
    )
    paid = {**{m: rates[m] for m in members}, **dict.fromkeys(unscored, HOUSE_RATE)}
    seats = weekly_seat_weights(members, contributions, paid, age=0, floor=floor)
    record["gated"] = dict.fromkeys(sorted(unscored), "its base could not be scored")
    record["members"] = [
        {
            "hotkey": known[m]["hotkey"],
            "body_sha256": m,
            "rate": rates[m],
            "contribution": contributions[m],
            "seat_weight": seats.get(m, 0.0),
        }
        for m in members
    ]
    return record


def soup_folder(root, record):
    """Where the files of ``record``'s soup are kept under the pool's ``weeks`` folder: the week
    that made it saved it (``_child`` "keep"). None when the week has no soup."""
    if not record["members"]:
        return None
    return Path(root) / record.get("kept_from", record["week_id"]) / "soup"


def prune(root, record):
    """Delete the soup files of every week but the current weekly soup's (``soup_folder`` of
    ``record``, the week just recorded); returns the weeks whose files went. Only that folder is
    read again, and a published week stays on the hub under its tag. Records, the answer cache and
    a soup being saved stay. Nothing goes when the week has no soup or its folder is missing."""
    folder = soup_folder(root, record)
    if folder is None or not folder.is_dir():
        return []
    removed = []
    for path in sorted(Path(root).glob("*/soup")):
        if path.is_dir() and path != folder and path.parent.name != "tmp":
            shutil.rmtree(path)
            removed.append(path.parent.name)
    return removed


RELEASE = "release"  # the pool's served model as a judge "member": its score is the stock score


def run_week(week_id, private, known, weekly, cases, cache, *, scope, score, bar, grade, stop, **settings):  # fmt: skip
    """Decide the week, grading what the judge still needs one model at a time. Returns the record
    (``decide``), or None when ``stop()`` says to give way (a nightly round, the end of the window);
    a later call resumes from the cache.

    ``grade(key, members)`` grades a chunk of the sealed items ``members``' soup has no answer for
    and stores them in ``cache`` under ``key``. It is called until the soup is complete, with
    ``stop`` checked before each call, so the GPU is never held for more than a chunk."""
    ids = [c["id"] for c in cases]
    evaluate = cached_scores(cases, cache, scope=scope, score=score)
    while not stop():
        try:
            stock = evaluate((RELEASE,))
            return decide(week_id, private, known, weekly, evaluate, bar=bar, stock=stock, **settings)  # fmt: skip
        except Missing as missing:
            before = len(cache.get(missing.key, ids))
            grade(missing.key, missing.members)
            if len(cache.get(missing.key, ids)) <= before:
                raise RuntimeError(f"grading {missing.key} made no progress") from None
    return None


REPORT_RESAMPLES = 1000  # redraws behind each weekly report comparison's SD
REPORT_SEED = 20261116


def week_report(record, weekly, private, cases, cache, *, scope, score, paired):
    """The week's private sealed-set report (ZIL-202), from cached answers only: the week's soup
    against last week's soup, stock and the best fully graded single body, each ``paired(rows_a,
    rows_b)`` item by item with the family that moves the difference most; and the round's
    nightly score next to the sealed score when the week kept the round's soup. None when the
    week has no soup. Raises ``Missing`` if the week's soup or stock is not fully graded."""
    if not record["members"]:
        return None
    ids, evaluate = [c["id"] for c in cases], cached_scores(cases, cache, scope=scope, score=score)

    def rows(members):
        got = cache.get(soup_key(members, scope), ids)
        if len(got) < len(ids):
            raise Missing(soup_key(members, scope), members)
        return [got[i] for i in ids]

    def graded(members):
        try:
            return evaluate(members)
        except Missing:
            return None

    this = tuple(sorted(m["body_sha256"] for m in record["members"]))
    last = tuple(sorted(m["body_sha256"] for m in weekly["members"])) if weekly else None
    bodies = [((b,), graded((b,))) for b in sorted({*private.get("solo", {}), *this})]
    body = max((pair for pair in bodies if pair[1] is not None), key=lambda p: p[1], default=None)
    comparisons = []
    for against, members in (("last week", last), ("stock", (RELEASE,)), ("best single body", body and body[0])):  # fmt: skip
        if not members or tuple(members) == this:
            continue
        result = paired(rows(members), rows(this))
        without = result.pop("without")
        family = max(without, key=lambda f: abs(result["difference"] - without[f]), default=None)
        comparisons.append({
            "against": against, "members": list(members), **result,
            "family": family and {"name": family, "difference_without": without[family]},
        })  # fmt: skip
    sealed = evaluate(this)
    nightly = None
    if private.get("soup_sha256") and private.get("soup_sha256") == record.get("soup_sha256"):
        nightly = {"nightly": private["soup_score"], "sealed": sealed, "gap": sealed - private["soup_score"]}  # fmt: skip
    return {
        "week_id": record["week_id"], "round_id": record["round_id"], "items": len(cases),
        "score": sealed, "comparisons": comparisons, "nightly": nightly,
    }  # fmt: skip


class Reread:
    """The prediction cache under ``root``, read from disk on every ``get``: the grading child
    writes it in another process, and a ``PredictionCache`` keeps what it first read."""

    def __init__(self, root):
        self.root = root

    def get(self, key, ids):
        from . import soup_grade

        return soup_grade.PredictionCache(self.root).get(key, ids)


def sources(members, state_dir, chassis, *, rename):
    """``soup.build`` sources for a judge soup, as the round's: each body's folder under the pool's
    state with its tensor rename, the chassis itself for the release, and the kept copy of an
    admission soup a fine-tune is credited against."""
    out = []
    for member in members:
        if member == RELEASE:
            out.append((Path(chassis), None))
        elif member.startswith("admission-"):
            out.append((Path(state_dir) / "admission" / member.removeprefix("admission-"), None))
        else:
            folder = Path(state_dir) / "bodies" / member
            out.append((folder, rename(folder)))
    return out


def past(stop, now=None):
    """Whether the UTC clock time ``stop`` ("HH:MM", None for no limit) has been reached today."""
    if not stop:
        return False
    hour, minute = map(int, stop.split(":"))
    return (now or time.gmtime()[3:5]) >= (hour, minute)


def _write(path, value, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(
        value if isinstance(value, str) else json.dumps(value, sort_keys=True) + "\n"
    )
    if mode is not None:
        os.chmod(partial, mode)
    os.replace(partial, path)


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _child(request, root, step, *names):
    """One step of the judge in the GPU runtime (no launcher imports torch): ``cases`` fits the
    sealed set to the pool's token cap and names the cache scope, ``build`` writes a soup's
    checkpoint, ``grade`` answers its next ``CHUNK`` ungraded items and removes the checkpoint
    once none are left, ``keep`` saves the week's soup at its fitted temperature."""
    from . import d3, models, soup, soup_grade, soup_pool, soup_round

    model, state_dir = request["config"]["model"]["id"], Path(request["state_dir"])
    if step == "cases":
        sealed = soup_pool._bank(request["sealed"])
        cases = soup_pool.fit_bank(sealed, model)
        key = soup_round.bank_sha256(sealed)
        scope = f"{key[:16]}-{model}-{d3.pins(model)['files'][soup.READOUT][:12]}"
        _write(
            root / "cases.jsonl",
            "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases),
            0o600,
        )
        _write(root / "scope.json", {"scope": scope, "sealed_sha256": key, "items": len(cases)})
        return
    chassis = d3.pinned_base_path(model=model)
    if step == "keep":  # WEEK_ID TEMPERATURE MEMBER...: the soup as served, like a round's
        final, partial = root / names[0] / "soup", root / "tmp" / f"keep-{names[0]}"
        if not final.exists():
            shutil.rmtree(partial, ignore_errors=True)
            partial.parent.mkdir(parents=True, exist_ok=True)
            bodies = sources(names[2:], state_dir, chassis, rename=soup_round._rename)
            soup.build(partial, chassis, bodies, model=model, temperature=float(names[1]))
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, final)
        kept = {"soup_sha256": soup.soup_hash(final), "temperature": models.temperature(final)}
        _write(root / names[0] / "soup.json", kept)
        return
    key, checkpoint = names[0], root / "tmp" / names[0]
    if step == "build":
        partial = checkpoint.with_name(checkpoint.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.parent.mkdir(parents=True, exist_ok=True)
        soup.build(partial, chassis, sources(names[1:], state_dir, chassis, rename=soup_round._rename), model=model)  # fmt: skip
        os.replace(partial, checkpoint)
        return
    cases, cache = _lines(root / "cases.jsonl"), soup_grade.PredictionCache(root / "cache")
    have = cache.get(key, [c["id"] for c in cases])
    todo = [c for c in cases if c["id"] not in have]
    soup_grade.grade(key, todo[:CHUNK], cache, soup_grade.production_runner(checkpoint, request["runner"]["device"]))  # fmt: skip
    if len(todo) <= CHUNK:
        shutil.rmtree(checkpoint, ignore_errors=True)


def _round_running(directory):
    """A nightly soup round of any pool under the validator ``directory`` is running now."""
    from . import soup_pool

    for path in Path(directory, "base-pools").glob("*/soup/job.json"):
        try:
            job = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        pool = path.parent.parent.name
        if soup_pool._alive(job.get("pid"), job.get("pid_started")) and not soup_pool.recorded(
            directory, pool, job.get("round_id")
        ):
            return True
    return False


def run(path, stop=None):
    """The weekly judge for the request at ``path`` (validator python). Grades on the sealed set
    under the shared compute lock, a chunk at a time, and writes ``weeks/<week_id>/record.json``
    and ``weeks/week.json`` under the pool's state, with a new weekly soup's files beside the
    record (``soup_folder``). It gives way, to be started again later, when a
    nightly round runs or the UTC time ``stop`` is reached. Nothing here sets weights: the record
    is read by whoever pays on it."""
    from . import runtime, soup_grade, soup_round

    request = json.loads(Path(path).read_text())
    config, state_dir, runner = request["config"], Path(request["state_dir"]), request["runner"]
    root, week_id = state_dir / "weeks", request["week_id"]
    done = root / week_id / "record.json"
    if done.exists():  # started again only to publish it (``epoch``)
        record = json.loads(done.read_text())
        _publish(request, state_dir, root, record)
        return record
    log = root / "week.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def child(*step):
        return [runner["runtime_python"], "-m", "zils.soup_week", str(path), *step]

    with log.open("ab") as output:
        subprocess.run(child("cases"), stdout=output, stderr=subprocess.STDOUT, check=True)
    scope = json.loads((root / "scope.json").read_text())
    cases = _lines(root / "cases.jsonl")
    secret = hmac.new(
        soup_round.sketch_seed(config, state_dir),
        b"weekly-split:" + scope["sealed_sha256"].encode(),
        hashlib.sha256,
    ).digest()  # one split per sealed set, so every week is scored on the same items
    scoring = config.get("scoring", soup_grade.DEFAULT_SCORING)
    directory = state_dir.parent.parent.parent  # <validator>/base-pools/<pool>/soup

    def grade(key, members):
        if not (root / "tmp" / key).exists():
            with log.open("ab") as output:
                subprocess.run(child("build", key, *members), stdout=output, stderr=subprocess.STDOUT, check=True)  # fmt: skip
        for _ in range(CAPACITY_TRIES):
            try:
                started = time.time()
                runtime.run_child(child("grade", key), log, runner["device"], timeout=3600, model=config["model"]["id"])  # fmt: skip
                print(f"soup week: graded a chunk of {key} in {time.time() - started:.0f} s", flush=True)  # fmt: skip
                return
            except runtime.CapacityUnavailable:
                time.sleep(max(1, runner["poll"]))
        raise RuntimeError("the weekly judge found no GPU capacity")

    weekly, cache = root / "week.json", Reread(root / "cache")
    private = json.loads((state_dir / "rounds" / request["round_id"] / "private.json").read_text())
    previous = json.loads(weekly.read_text()) if weekly.exists() else None
    record = run_week(
        week_id,
        private,
        json.loads((state_dir / "pool.json").read_text())["bodies"],
        previous,
        cases,
        cache,
        scope=scope["scope"],
        score=lambda cases, rows: soup_grade.score(cases, rows, scoring=scoring, secret=secret),
        bar=request["bar"],
        grade=grade,
        stop=lambda: past(stop) or _round_running(directory),
    )
    if record is None:
        print("soup week: stopped to give way; start it again to resume", flush=True)
        return None
    if record["passed"]:  # save the new soup, served at the temperature its sealed answers fit
        ids = [c["id"] for c in cases]
        rows = cache.get(soup_key(record["candidate"], scope["scope"]), ids)
        fitted = soup_grade.evaluate(cases, [rows[i] for i in ids], scoring=scoring, secret=secret)
        with log.open("ab") as output:
            subprocess.run(child("keep", week_id, repr(fitted["temperature"]), *record["candidate"]), stdout=output, stderr=subprocess.STDOUT, check=True)  # fmt: skip
        record.update(json.loads((root / week_id / "soup.json").read_text()))
    record = {**record, "pool_id": config["pool_id"], **scope}
    _write(done, record)
    _write(weekly, record)
    if scoring == "calibrated_brier":
        try:  # a record only (ZIL-202): it never holds up the week
            report = week_report(
                record, previous, private, cases, cache, scope=scope["scope"],
                score=lambda cases, rows: soup_grade.score(cases, rows, scoring=scoring, secret=secret),
                paired=lambda a, b: soup_grade.paired(cases, a, b, secret=secret, resamples=REPORT_RESAMPLES, seed=REPORT_SEED),
            )  # fmt: skip
            if report:
                _write(root / week_id / "report.json", report, 0o600)
        except Exception as error:  # noqa: BLE001
            print(f"soup week {week_id}: no report ({error!r})", flush=True)
    _publish(request, state_dir, root, record)
    try:  # disk only: it never holds up the week
        if removed := prune(root, record):
            print(
                f"soup week {week_id}: removed the soup files of {', '.join(removed)}", flush=True
            )
    except OSError as error:
        print(f"soup week {week_id}: old soups not removed ({error!r})", flush=True)
    seated = sum(1 for m in record["members"] if m["seat_weight"] > 0)
    print(
        f"soup week {week_id}: {'passed' if record['passed'] else 'kept the current soup'}, "
        f"{record['score']:.2f} against {record['current_score']:.2f}, "
        f"{len(record['members'])} members, {seated} seated",
        flush=True,
    )
    return record


def week_of(day):
    """(week id, judge day) for a nightly round's ``day`` (an ISO date): a week is named after the
    judge weekday at or before that day."""
    date = datetime.date.fromisoformat(day)
    judged = date - datetime.timedelta(days=(date.weekday() - JUDGE_WEEKDAY) % 7)
    year, week, _ = judged.isocalendar()
    return f"{year}-w{week:02d}", judged.isoformat()


def weeks(config, directory):
    """The validator's local ``soup_weeks`` setting, {pool: {"sealed": the sealed set's path,
    resolved against the validator ``directory``, "bar": points a new soup must gain on the current
    weekly soup}}, plus "publish", the Hugging Face repo the week's soup is uploaded to, for the
    validator that publishes it (ZIL-206). Without it no pool has a weekly judge."""
    value = config.get("soup_weeks", {})
    if not isinstance(value, dict):
        raise ValueError("soup_weeks must map pools to their sealed set and bar")
    out = {}
    for pool, entry in value.items():
        if (
            not isinstance(entry, dict)
            or not {"sealed", "bar"} <= set(entry) <= {"sealed", "bar", "publish"}
            or not isinstance(entry["sealed"], str)
            or not entry["sealed"]
            or type(entry["bar"]) not in (int, float)
            or entry["bar"] < 0
        ):
            raise ValueError("a soup_weeks entry needs sealed (a path) and bar (0 or more)")
        publish = entry.get("publish")
        if "publish" in entry and (
            not isinstance(publish, str)
            or len(publish.split("/")) != 2
            or not all(publish.split("/"))
        ):
            raise ValueError("a soup_weeks publish is a Hugging Face repo, owner/name")
        sealed = str((Path(directory) / entry["sealed"]).resolve())
        out[pool] = {"sealed": sealed, "bar": float(entry["bar"])}
        if publish:
            out[pool]["publish"] = publish
    return out


def public_week(record):
    """The week's public part, which pay reads: its soup and seats, contributions to the nearest
    half point as in a round's public record. Sealed-set scores and the trace stay private."""
    from .soup_publish import _half_point

    return {
        "week_id": record["week_id"],
        "round_id": record["round_id"],
        "soup_sha256": record.get("soup_sha256"),
        "kept_from": record.get("kept_from"),
        "members": [
            {
                **{k: m[k] for k in ("hotkey", "body_sha256", "rate", "seat_weight")},
                "contribution": _half_point(m["contribution"], SEAT_BAR),
            }
            for m in record["members"]
        ],
    }


def week_file(record, bodies):
    """The published week's public facts (``WEEK_FILE``): which soup it is, from which bodies, and
    the hash miners check it against. Sealed-set scores, contributions and the trace stay private."""
    members = []
    for m in record["members"]:
        info = bodies.get(m["body_sha256"], {})
        members.append(
            {
                "body_sha256": m["body_sha256"],
                "hotkey": m["hotkey"],
                "repo": info.get("repo"),
                "revision": info.get("revision"),
            }
        )
    return {
        "pool_id": record["pool_id"],
        "week_id": record["week_id"],
        "round_id": record["round_id"],
        "kept_from": record.get("kept_from"),
        "soup_sha256": record["soup_sha256"],
        "temperature": record["temperature"],
        "members": members,
    }


def week_card(week, repo):
    """The model card of a published weekly soup (``week_file``'s facts)."""
    tier = TIERS.get(week["pool_id"], week["pool_id"])
    rows = "".join(
        f"| [{m['repo']}](https://huggingface.co/{m['repo']}/tree/{m['revision']}) @ "
        f"`{m['revision'][:7]}` | `{m['body_sha256'][:12]}` |\n"
        if m["repo"] and m["revision"]
        else f"| (not recorded) | `{m['body_sha256'][:12]}` |\n"
        for m in week["members"]
    )
    kept = (
        f"The judge kept the soup of {week['kept_from']}; these are the same weights.\n\n"
        if week.get("kept_from")
        else ""
    )
    return (
        "---\nlicense: apache-2.0\ntags:\n  - decision-model\n  - model-soup\n  - merge\n"
        f"  - zils\nlibrary_name: transformers\n---\n\n# {tier} weekly soup, {week['week_id']}\n\n"
        f"The {tier} mining base for the week after {week['week_id']}: the weekly soup the weekly "
        "judge of the validator publishing this repo picked on its private sealed set, a plain weight average of the "
        "bodies below, which miners trained and published. Miners train from it; it is **not** a "
        f"{tier} release, and customer training and serving stay on the released model.\n\n"
        f"{kept}| Ingredient | Body hash |\n|---|---|\n{rows}\n"
        f"- **Soup hash:** `{week['soup_sha256']}` (`zils.soup.soup_hash` of the weights)\n"
        f"- **Temperature:** {week['temperature']} (fitted on the sealed set, in the metadata)\n"
        f"- **Round:** {week['round_id']}\n\n"
        "Each ingredient keeps its own permissive licence (Apache-2.0, MIT or BSD, which the "
        "validator requires of every body); see its repository.\n\n"
        f"Download a week with `zils-miner weekly-base --pool {week['pool_id']}` (add `--week "
        f"{week['week_id']}` for this one), which checks the soup hash. Each week is a tag of "
        f"[{repo}](https://huggingface.co/{repo}); `main` is the latest.\n"
    )


def unpublished(root, record):
    """Whether ``record``'s week has a soup that is not uploaded yet (no ``published.json``)."""
    if not record.get("members"):
        return False
    return not (Path(root) / record["week_id"] / "published.json").exists()


def publish(record, root, repo, *, bodies, api):
    """Upload the week's soup (``soup_folder``) to the Hugging Face ``repo`` in one commit, with its
    card and ``WEEK_FILE``, and tag it with the week id; ``main`` is then the latest week. A kept
    soup is uploaded again under the new week (the hub stores the same files once). Records the
    upload in ``<week>/published.json`` and returns it; a week already uploaded is not uploaded
    again, and a week with no soup returns None. ``api`` is a ``huggingface_hub.HfApi``."""
    from huggingface_hub import CommitOperationAdd

    folder = soup_folder(root, record)
    if folder is None:
        return None
    done = Path(root) / record["week_id"] / "published.json"
    if done.exists():
        return json.loads(done.read_text())
    week = week_file(record, bodies)
    own = {"README.md", WEEK_FILE}
    operations = [
        CommitOperationAdd(
            path_in_repo=path.relative_to(folder).as_posix(), path_or_fileobj=str(path)
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.relative_to(folder).as_posix() not in own
    ]
    operations += [
        CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=week_card(week, repo).encode()
        ),
        CommitOperationAdd(
            path_in_repo=WEEK_FILE,
            path_or_fileobj=(json.dumps(week, indent=1, sort_keys=True) + "\n").encode(),
        ),
    ]
    tier = TIERS.get(record["pool_id"], record["pool_id"])
    commit = api.create_commit(
        repo_id=repo,
        operations=operations,
        commit_message=f"{tier} weekly soup {record['week_id']}",
    )
    api.create_tag(repo_id=repo, tag=record["week_id"], revision=commit.oid, exist_ok=True)
    result = {"repo": repo, "tag": record["week_id"], "revision": commit.oid}
    _write(done, result)
    return result


def _publish(request, state_dir, root, record):
    """``publish`` for the judge's request, when it names a repo, with the token in the
    validator's ``PUBLISH_TOKEN`` file; a failure (that file missing too) is logged and the
    validator loop starts it again later (``epoch``). Never holds up the week or its pay."""
    repo = request.get("publish")
    if not repo or not unpublished(root, record):
        return
    try:
        from huggingface_hub import HfApi, constants

        directory = Path(state_dir).parent.parent.parent  # <validator>/base-pools/<pool>/soup
        token = (directory / PUBLISH_TOKEN).read_text().strip()
        bodies = json.loads((Path(state_dir) / "pool.json").read_text())["bodies"]
        # The validator runs with HF_HUB_OFFLINE so it never downloads models; the hub then refuses
        # every request, so offline mode is lifted for the upload only.
        offline, constants.HF_HUB_OFFLINE = constants.HF_HUB_OFFLINE, False
        try:
            result = publish(record, root, repo, bodies=bodies, api=HfApi(token=token))
        finally:
            constants.HF_HUB_OFFLINE = offline
        print(
            f"soup week {record['week_id']}: published {repo} at {result['revision']}", flush=True
        )
    except Exception as error:  # noqa: BLE001
        print(f"soup week {record['week_id']}: not published ({type(error).__name__})", flush=True)


def closed_seats(week, bodies, listed, before):
    """The week's paid seats whose body is no longer public (ZIL-205): {"week_id", "bodies"}.

    ``bodies`` is the pool's {body: {"repo", "revision"}}, ``listed(repo, revision)`` lists the
    committed revision (``commitments.revision_files``), and ``before`` is the last night's result.
    A revision that is private (401, 403), gone (404) or no longer that repo's commit closes the seat
    for the rest of the week; a network failure leaves it open. A new week starts with none closed."""
    import urllib.error

    week_id = week["week_id"]
    closed = set(before["bodies"]) if before and before.get("week_id") == week_id else set()
    for member in week["members"]:
        body, info = member["body_sha256"], bodies.get(member["body_sha256"])
        if member["seat_weight"] <= 0 or body in closed or info is None:
            continue
        try:
            listed(info["repo"], info["revision"])
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404):
                closed.add(body)
        except ValueError:
            closed.add(body)
        except OSError:
            pass
    return {"week_id": week_id, "bodies": sorted(closed)}


def attach(config, directory, pool, decision, *, now):
    """``decision`` (the pool's nightly public record) with the current week's public part added as
    "week", for ``soup_round.soup_weights``. Unchanged for a pool without a weekly judge or before
    its first week. A week whose round is more than ``MAX_WEEK_DAYS`` old seats nobody."""
    if pool not in weeks(config, directory):
        return decision
    path = Path(directory) / "base-pools" / pool / "soup" / "weeks" / "week.json"
    if not path.exists():
        return decision
    week = public_week(json.loads(path.read_text()))
    day = datetime.datetime.fromisoformat(week["round_id"][-10:]).replace(tzinfo=datetime.UTC)
    if now - day.timestamp() > MAX_WEEK_DAYS * 86400:
        week["members"] = []
    return {**decision, "week": week}


def new_request(nightly, sealed, week_id, bar, publish=None):
    """The judge's request for the nightly round whose request is ``nightly``: that round's pool
    config, state and runner, pinned to its ``round_id``, and the repo the week's soup is
    published to (``publish``), if any."""
    return {
        "config": nightly["config"],
        "state_dir": nightly["state_dir"],
        "runner": nightly["runner"],
        "round_id": nightly["round_id"],
        "sealed": str(Path(sealed).resolve()),
        "week_id": week_id,
        "bar": float(bar),
        **({"publish": publish} if publish else {}),
    }


def _judge_running(directory):
    """The pool whose weekly judge is running now under the validator ``directory``, or None."""
    from . import soup_pool

    for path in sorted(Path(directory, "base-pools").glob("*/soup/weeks/job.json")):
        try:
            job = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if soup_pool._alive(job.get("pid"), job.get("pid_started")):
            return path.parent.parent.parent.name
    return None


def epoch(config, directory, *, start):
    """Start each ``soup_weeks`` pool's weekly judge when it is due; never waits for one. Returns
    {pool: summary}.

    The judge is due once the pool's latest finished nightly round is a Monday's and that week has
    no record. ``start(pool, request path)`` starts it and returns its process id (or None). It runs
    one pool at a time and never beside a nightly round; one that gave way or died is started again
    on a later pass, up to ``MAX_STARTS`` times. If a later round finishes first the week is missed
    and the current weekly soup stays, as it does after any failure reported here."""
    from . import soup_pool

    try:
        pools = weeks(config, directory)
    except ValueError as error:
        return {"error": f"{type(error).__name__}: {error}"[:400]}
    summary = {}
    for pool, entry in pools.items():
        try:
            latest = soup_pool.decision(directory, pool)
            if latest is None:
                continue
            round_id, state = latest["round_id"], soup_pool.state_dir(directory, pool)
            week_id, day = week_of(round_id.removeprefix(f"{pool}-"))
            summary[pool], root = {"week_id": week_id}, state / "weeks"
            if (root / week_id / "record.json").exists():
                summary[pool]["recorded"] = True
                summary[pool].update(_epoch_publish(pool, entry, root, week_id, directory, start))
                continue
            job = (
                json.loads((root / "job.json").read_text()) if (root / "job.json").exists() else {}
            )
            starts = job.get("starts", 0) if job.get("week_id") == week_id else 0
            if starts and soup_pool._alive(job.get("pid"), job.get("pid_started")):
                summary[pool]["running"] = True
            elif round_id != f"{pool}-{day}":
                summary[pool]["missed"] = "a later round finished before the judge did"
            elif not soup_pool.recorded(directory, pool, round_id):
                summary[pool]["waiting"] = "the round is not recorded yet"
            elif starts >= MAX_STARTS:
                raise RuntimeError(f"week skipped after {starts} starts")
            elif _round_running(directory):
                summary[pool]["waiting"] = "a nightly round is running"
            elif other := _judge_running(directory):
                summary[pool]["waiting"] = f"the {other} judge is running"
            else:
                nightly = json.loads((state / f"request-{round_id}.json").read_text())
                path = root / f"request-{week_id}.json"
                _write(
                    path,
                    new_request(
                        nightly, entry["sealed"], week_id, entry["bar"], entry.get("publish")
                    ),
                )
                job = {"week_id": week_id, "starts": starts + 1}
                _write(root / "job.json", {**job, "pid": None})  # a start counts even if it fails
                pid = start(pool, path)
                started = soup_pool._started(pid) if pid else None
                _write(root / "job.json", {**job, "pid": pid, "pid_started": started})
                summary[pool]["started"] = True
        except Exception as error:  # one pool's judge must never stop the validator's weights
            summary.setdefault(pool, {})["error"] = f"{type(error).__name__}: {error}"[:400]
    return summary


def _epoch_publish(pool, entry, root, week_id, directory, start):
    """For ``epoch``: start a judged week again to upload its soup when its setting names a repo
    and the upload has not happened (it failed, or the judge ran before the repo was set). Same
    rules as the judge: never beside a nightly round or another judge, ``MAX_STARTS`` tries."""
    from . import soup_pool

    record = json.loads((root / week_id / "record.json").read_text())
    if not entry.get("publish") or not unpublished(root, {**record, "week_id": week_id}):
        return {}
    job = json.loads((root / "job.json").read_text()) if (root / "job.json").exists() else {}
    tries = job.get("publish_starts", 0) if job.get("week_id") == week_id else 0
    if tries and soup_pool._alive(job.get("pid"), job.get("pid_started")):
        return {"publishing": True}
    if tries >= MAX_STARTS:
        raise RuntimeError(f"week {week_id} not published after {tries} tries")
    if _round_running(directory):
        return {"waiting": "a nightly round is running"}
    if other := _judge_running(directory):
        return {"waiting": f"the {other} judge is running"}
    path = root / f"request-{week_id}.json"
    _write(path, {**json.loads(path.read_text()), "publish": entry["publish"]})
    job = {**job, "week_id": week_id, "publish_starts": tries + 1}
    _write(root / "job.json", {**job, "pid": None})
    pid = start(pool, path)
    _write(root / "job.json", {**job, "pid": pid, "pid_started": soup_pool._started(pid) if pid else None})  # fmt: skip
    return {"publishing": True}


def background():
    """A ``start`` for the validator loop: a detached ``python -m zils.soup_week --run <request>``
    (``run``), its output in the pool's ``weeks/week.log``. Returns its pid."""
    from . import ROOT

    def start(pool, path):
        with (Path(path).parent / "week.log").open("ab") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "zils.soup_week", "--run", str(path)],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=ROOT,
            )
        return process.pid

    return start


def main(argv=None):
    """``--new NIGHTLY_REQUEST SEALED WEEK_ID BAR`` writes a judge request beside the pool's weeks;
    ``--run REQUEST [HH:MM]`` runs the judge until done or the UTC stop time; ``REQUEST STEP ...``
    is a GPU-runtime step (``_child``)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "--new":
        nightly = json.loads(Path(argv[1]).read_text())
        path = Path(nightly["state_dir"]) / "weeks" / f"request-{argv[3]}.json"
        _write(path, new_request(nightly, *argv[2:5]))
        print(path)
    elif argv[0] == "--run":
        run(argv[1], argv[2] if len(argv) > 2 else None)
    else:
        request = json.loads(Path(argv[0]).read_text())
        _child(request, Path(request["state_dir"]) / "weeks", *argv[1:])


if __name__ == "__main__":
    main()
