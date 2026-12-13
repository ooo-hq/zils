"""Soup rounds: greedy soup selection, contributions, seat and crown pay.

Each round, validators build a fresh uniform-weight average ("soup") of up to five model bodies from the
round's pool, chosen greedily (Wortsman et al. 2022, with a minimum gain per added member). The pool's
emission share pays five fixed seats of 16% each (80% in all) and 20% to the round's best single body (the
crown); any seat or crown nobody earns burns. The selection and pay functions are pure: grading is passed in as ``evaluate``.
``run`` orchestrates one round on a validator; its model, download and chain dependencies are injected.

A body is any hashable id (a body sha256 in production). ``evaluate(members)`` grades the uniform soup of a
sorted tuple of bodies and returns its exam score in points.
"""

import gc
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

# The margin and the crown margin are about 2.5 standard errors of the score differences they test,
# measured on the 31 Oct 2026 dry run by resampling items (ZIL-131) and scaled to the ~7,500 pooled
# decision items of a three-round window: a greedy step ~0.23, a leave-one-out contribution ~0.34,
# a solo score against another solo score ~0.5. The seat floor is the margin a body needs to join:
# about 1.5 standard errors of a contribution, so more seats are paid and more of them by chance.
MARGIN = 0.5  # minimum soup score gain (points) for greedy to add a body
MAX_MEMBERS = 5
SEAT_SHARE = 0.8
CROWN_SHARE = 0.2
FLOOR = 0.5  # minimum contribution (points) for a paid seat
CROWN_MARGIN = 1.2  # the crown's solo score over every house body's and the current soup's
NIGHT_SHARE = 0.2  # with a weekly soup: split over the bodies a night's soup takes in (ZIL-205)
HOUSE_RATE = 0.0  # open models known at launch: seated but unpaid
SCOUT_RATE = 0.25  # open models released after launch, submitted by a scout
TRAINER_RATE = 1.0
RATES = (HOUSE_RATE, SCOUT_RATE, TRAINER_RATE)
_EPS = 1e-9  # score differences are floats; 3.5 - 3.0 must clear a 0.5 margin
# A fine-tune is a body whose change is mostly (EXPLAINED_MIN) allowed bases. Its seat is credited
# against each base explaining at least BASE_MIN of it (``base_contributions``, ZIL-117); if one
# of those bases is a listed public model, which is not graded, it is paid as a scout instead.
EXPLAINED_MIN = 0.5
BASE_MIN = 0.1


def greedy(solo, evaluate, *, margin=MARGIN, max_members=MAX_MEMBERS, order_key, stop=None):
    """Greedy soup over ``solo`` ({body: solo score}). Returns (members, trace).

    Bodies are tried in solo-score order, ties broken by ``order_key(body)`` (earlier commitment first).
    The soup starts as the best body alone, which is not re-evaluated; each next body joins only if the
    soup's score rises by at least ``margin``. Selection stops once the soup has ``max_members``.
    ``members`` is a sorted tuple; each trace row is {"try", "score", "best_before", "accepted"}.

    ``stop(trial, soup)``, when given, may end a trial before it is evaluated: it returns None to
    let the trial run, or {"gain", "items"}, the trial's gain over the soup so far on the ``items``
    cases it was graded on. A stopped trial is not accepted; its row carries ``stopped_items`` and
    its ``score`` is ``best_before`` plus that gain.
    """
    if not solo:
        raise ValueError("greedy soup needs at least one body")
    if type(max_members) is not int or max_members < 1:
        raise ValueError("max_members must be a positive integer")
    order = sorted(solo, key=lambda body: (-solo[body], order_key(body)))
    soup, best, trace = (order[0],), solo[order[0]], []
    for body in order[1:]:
        if len(soup) >= max_members:
            break
        trial = tuple(sorted((*soup, body)))
        stopped = stop(trial, soup) if stop else None
        if stopped is not None:
            trace.append(
                {"try": list(trial), "score": best + stopped["gain"], "best_before": best,
                 "accepted": False, "stopped_items": stopped["items"]}
            )  # fmt: skip
            continue
        score = evaluate(trial)
        accepted = score - best >= margin - _EPS
        trace.append(
            {"try": list(trial), "score": score, "best_before": best, "accepted": accepted}
        )
        if accepted:
            soup, best = trial, score
    return soup, trace


def keep_current(members, *, current, soup_bar, solo, evaluate, margin=MARGIN):
    """Greedy's soup ``members`` replaces the ``current`` soup only if it scores at least ``margin``
    above ``soup_bar`` (the current soup on the same items), like a body joining the soup (ZIL-193).
    Otherwise a light re-tune of the current soup could take its place, and its members' seats,
    for a gain within noise. A current soup with a member not graded this round cannot be served
    again, so greedy's soup stands. Returns (members, trace row or None)."""
    members = tuple(sorted(members))
    if not current or soup_bar is None or members == current or any(m not in solo for m in current):
        return members, None
    score = evaluate(members)
    accepted = score - soup_bar >= margin - _EPS
    row = {
        "try": list(members),
        "score": score,
        "best_before": soup_bar,
        "accepted": accepted,
        "versus": "current",
    }
    return (members if accepted else current), row


def leave_one_out(members, evaluate, *, baseline=None):
    """Each member's contribution: the soup's score minus the score of the soup without that member.

    A one-member soup has no smaller soup, so its contribution is its score minus ``baseline``, the
    chassis (stock) score, which the caller must pass in that case.
    """
    members = tuple(sorted(members))
    if not members:
        raise ValueError("leave-one-out needs at least one member")
    full = evaluate(members)
    if len(members) == 1:
        if baseline is None:
            raise ValueError("a one-member soup needs the chassis baseline score")
        return {members[0]: full - baseline}
    return {m: full - evaluate(tuple(b for b in members if b != m)) for m in members}


def base_contributions(members, evaluate, bases, *, base_score, baseline=None):
    """Contributions that credit a fine-tune with what it adds over its base (ZIL-117). Returns
    ({member: contribution}, {members with a base that could not be scored}).

    ``bases`` is {body: [ingredient]} for the members that are mostly made of allowed bases; every
    other member keeps its leave-one-out contribution. A fine-tune's contribution is the soup's
    score minus the score of the soup with a base in the fine-tune's place (``base_score``, which
    returns None if that soup cannot be scored), for the base that leaves it least, and never more
    than leave-one-out: a base that would hurt the soup would not have been seated. A base already
    seated takes no second place, so leave-one-out stands. A base of None cannot be scored.
    """
    members = tuple(sorted(members))
    contributions = leave_one_out(members, evaluate, baseline=baseline)
    full, unscored = evaluate(members), set()
    for member in members:
        rest = tuple(m for m in members if m != member)
        for base in bases.get(member, ()):
            if base in rest:
                continue
            score = None if base is None else base_score(tuple(sorted((*rest, base))))
            if score is None:
                unscored.add(member)
            else:
                contributions[member] = min(contributions[member], full - score)
    return contributions, unscored


def fine_tune_bases(shares, house):
    """Which bodies are fine-tunes, and of what (ZIL-117). Returns ({body: [base]}, {bodies paid at
    most the scout rate}).

    ``shares`` is {body: {base: share}} from ``soup_copies.base_shares`` with bases named
    ``house:<sha256>``, ``public:<repo>``, ``soup`` (the soup the body was admitted against),
    ``week`` (the weekly soup it was admitted beside, when that differed) and ``release``. A body
    mostly made of allowed bases is credited against each of them that explains enough of it
    (``base_contributions``). If a listed public model is one of them, the body is paid as a scout
    instead, since listed models are not graded. House bodies and bodies mostly
    their own are in neither result.
    """
    named, scouts = {}, set()
    for body, split in shares.items():
        if body in house or sum(split.values()) < EXPLAINED_MIN - _EPS:
            continue
        names = [name for name, share in split.items() if share >= BASE_MIN - _EPS]
        if any(name.startswith("public:") for name in names):
            scouts.add(body)
        elif names:
            named[body] = names
    return named, scouts


def admission_soup(info, known):
    """The members of the soup a body was admitted against that are still known, sorted."""
    return tuple(sorted(s for s in info.get("admitted_soup", ()) if s in known))


def admission_week(info, known):
    """The members of the weekly soup a body was admitted beside that are still known, sorted."""
    return tuple(sorted(s for s in info.get("admitted_week", ()) if s in known))


def weekly_soup(state_dir, known):
    """The members of the pool's current weekly soup (``weeks/week.json``, ZIL-204) that are known
    bodies, sorted; () without a weekly judge or before its first soup. Miners are told to train
    from it (ZIL-206), so intake and the fine-tune credit treat it as an allowed base."""
    path = Path(state_dir) / "weeks" / "week.json"
    if not path.exists():
        return ()
    members = json.loads(path.read_text()).get("members") or []
    return tuple(sorted(m["body_sha256"] for m in members if m["body_sha256"] in known))


def admission_key(members):
    """The name of the kept copy of the admission soup ``members``."""
    return hashlib.sha256("+".join(members).encode()).hexdigest()[:32]


def _check_rate(rate):
    if rate not in RATES:
        raise ValueError("rate must be one of " + ", ".join(map(str, RATES)))
    return rate


def seat_weights(members, contributions, rates, *, share=SEAT_SHARE, floor=FLOOR):
    """Seat pay as fractions of the pool's share.

    Each member whose contribution is at least ``floor`` holds one fixed seat worth ``share`` /
    MAX_MEMBERS, however many others are seated, multiplied by the member's rate: a house ingredient
    keeps its seat at 0.0 and a scout gets a quarter. Members below the floor are omitted. Unfilled and
    unpaid seats burn; if nobody clears the floor the result is {}.
    """
    paid = [m for m in members if contributions[m] >= floor - _EPS]
    return {m: share / MAX_MEMBERS * _check_rate(rates[m]) for m in paid}


def join_weights(members, *, previous, paid, rates, contributions, share=NIGHT_SHARE, floor=FLOOR):
    """Nightly pay for the bodies this night's soup took in (ZIL-205): members not in the
    ``previous`` soup, never ``paid`` for joining before, and whose contribution clears the seat
    ``floor`` split ``share`` equally, each part times the body's rate. A house body takes its part
    unpaid; the rest burns, as does a night with no such member. Returns {body: weight}."""
    new = [
        m
        for m in sorted(members)
        if m not in set(previous) and m not in set(paid) and contributions[m] >= floor - _EPS
    ]
    return {m: share / len(new) * _check_rate(rates[m]) for m in new}


def crown_weight(
    solo, rates, house, *, share=CROWN_SHARE, margin=CROWN_MARGIN, soup_score=None, order_key
):
    """The crown: the best solo body that is not a house ingredient gets ``share`` times its rate,
    provided its solo score beats every house body's, and ``soup_score`` (the current soup on the
    same subset, None before the first soup), by at least ``margin``.

    Ties go to the earlier commitment (``order_key``). With no eligible body, or a best body that does
    not clear the bar, the result is {} and the crown share burns.
    """
    eligible = [body for body in solo if body not in house]
    if not eligible:
        return {}
    best = min(eligible, key=lambda body: (-solo[body], order_key(body)))
    bars = [solo[h] for h in solo if h in house]
    if soup_score is not None:
        bars.append(soup_score)
    if any(solo[best] - bar < margin - _EPS for bar in bars):
        return {}
    return {best: share * _check_rate(rates[best])}


def _weight(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("soup weights must be finite and non-negative")
    return value


def soup_weights(decision, members):
    """{uid: weight} for one soup pool, from a round record and the metagraph roster.

    ``decision`` is {"pool_id", "members": [{"hotkey", "body_sha256", "rate", "contribution",
    "seat_weight"}], "crown": {"hotkey", "body_sha256", "rate", "weight"} | None}; ``members`` is
    {uid: {"hotkey": ...}}. Seat and crown weights are summed per hotkey; hotkeys no longer registered
    are dropped, so their share burns. Weights are fractions of the pool's share and total at most one;
    the caller burns the remainder.

    With a weekly soup (``decision["week"]``, attached by ``soup_week.attach``) the week's seats and
    the night's ``joins`` are paid instead of the nightly seats and the crown (ZIL-205).
    """
    if not isinstance(decision, dict) or not isinstance(decision.get("members"), list):
        raise ValueError("soup decision needs a members list")
    if "week" in decision:
        week, closed = decision["week"], decision.get("closed") or {}
        shut = set(closed.get("bodies", ())) if closed.get("week_id") == week.get("week_id") else ()
        rows = [
            (row["hotkey"], _weight(row["seat_weight"]))
            for row in week["members"]
            if row["body_sha256"] not in shut
        ]
        rows += [(row["hotkey"], _weight(row["weight"])) for row in decision.get("joins", [])]
    else:
        rows = [(row["hotkey"], _weight(row["seat_weight"])) for row in decision["members"]]
        crown = decision.get("crown")
        if crown is not None:
            rows.append((crown["hotkey"], _weight(crown["weight"])))
    if sum(w for _, w in rows) > 1 + _EPS:
        raise ValueError("soup decision pays more than the pool's share")
    uid_by_hotkey = {item["hotkey"]: int(uid) for uid, item in members.items()}
    result = {}
    for hotkey, weight in rows:
        if hotkey in uid_by_hotkey and weight > 0:
            uid = uid_by_hotkey[hotkey]
            result[uid] = result.get(uid, 0.0) + weight
    return result


# ---- Round orchestration -------------------------------------------------------------------------

SUBSET_SIZE = (
    3000  # round items graded per body; drawn fresh from the private round bank each round
)
SCREEN_SIZE = 300  # items a new body is screened on before it can join the pool
MAX_POOL = 20  # bodies graded alone and offered to the greedy soup each round
MAX_NEW_PER_ROUND = (
    6  # new bodies admitted per round (disk and download time); the rest wait a round
)
PRUNE_ROUNDS = 1  # a body out of the pool this many rounds loses its folder (hash and sketch kept)
# Intake starts a download only while free disk would stay above this after a body of the pool's
# largest size; later claims wait for the next round (ZIL-163: a full disk stops the validator).
MIN_FREE_DISK_BYTES = 60 * 1024**3
# Intake downloads up to this many later claims while it checks the current one (ZIL-151): one
# slow repo no longer holds up the rest. Checks and admission still run one at a time in claim
# order, so the round's records match a serial run. 0 downloads one claim at a time.
PREFETCH_CLAIMS = 3


def free_disk_bytes(path):
    """Free bytes on the filesystem holding `path`."""
    return shutil.disk_usage(path).free


SOUP_CACHE_ROUNDS = 3  # a soup's cached predictions are dropped after this many rounds unused
DECISION_ROUNDS = 3  # seats and the crown are scored on the items of this round and the last two
ITEM_SECONDS = 0.065  # GPU time to predict one item (54-62 ms measured on a 48 GB card)
KEY_SECONDS = 35  # GPU time to build and load one body or soup before it predicts
RESERVE_SECONDS = 1800  # kept free under the round deadline for the final soup and the records
MAX_CLAIMS_PER_ROUND = 12  # commitments downloaded per round, failed ones included
MAX_DOWNLOAD_BYTES_PER_ROUND = 60 * 1024**3  # bytes downloaded per round, failed claims included
MAX_KNOWN_PUBLIC_BYTES_PER_ROUND = 16 * 1024**3  # known-public bytes resolved per round
# A known public repo may carry tensors a body leaves out (an untied lm_head), so it is fetched
# within this multiple of the pool's body cap; only its language layers are read.
KNOWN_PUBLIC_CAP_FACTOR = 2
KNOWN_PUBLIC_SECONDS = 7200  # no new known-public download starts after this much of a round
KNOWN_PUBLIC_DEADLINE_RESERVE = 4 * 3600  # nor this close to the round deadline (intake, grading)
OTHERS_MAX = 0.3  # share other hotkeys' bodies may add to a body's fit beyond the house bodies
FAILED_CLAIM_BACKOFF_ROUNDS = (
    3  # rounds a hotkey sits out after a claim fails validation or download
)
TRANSPORT_STRIKES = 3  # rounds a claim's download may fail before the claim is retired
# Rounds a body hash stays held by the first hotkey seen committing it after that hotkey's
# commitment leaves the chain (its hotkey was evicted): no other hotkey can claim the hash meanwhile,
# and a re-commit by the holder keeps its first commitment block's place in line.
CLAIM_HOLD_ROUNDS = 14
GRADE_CHUNK = 200  # items graded per cache write, so a timed-out round keeps its progress
# Early stop (a pool's ``early_stop``): a soup greedy tries is graded on growing slices of the
# decision items and dropped once at most EARLY_STOP_SHARE of the redraws of a slice reach the join
# margin. Replayed on 285 recorded d3-mini and d3-lite trials this skipped 59% to 70% of the
# trial grading and stopped none of the 8 accepted joins (docs/model-pools.md).
EARLY_STOP_SLICES = (0.1, 0.2, 0.3, 0.5)
EARLY_STOP_SHARE = 0.02
EARLY_STOP_RESAMPLES = 500
GRADE_STRIKES = 3  # rounds a body may fail grading (with a healthy chassis) before it is banned
_GPU_FAULTS = ("cuda", "out of memory", "cublas", "cudnn", "nccl", "device-side", "accelerator")
_ROUND_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def round_seed(block_hash, pool_id):
    """The round's seed: sha256 of the seed block's hash and the pool id."""
    return hashlib.sha256(f"{block_hash}:{pool_id}".encode()).digest()


def bank_sha256(bank):
    """Commitment to the round bank's content, so cached rows are never shared between banks."""
    from .soup_publish import canonical_json

    return hashlib.sha256(canonical_json(sorted(bank, key=lambda c: c["id"]))).hexdigest()


def default_rate(sha256, info, house):
    """House ingredients are seated unpaid; every other body is paid as a trainer's.

    The scout/trainer rate (``soup_rates.rate``) replaces this through ``run(rates=...)``.
    """
    return HOUSE_RATE if sha256 in house else TRAINER_RATE


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(partial, path)


def _read_json(path, default):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def _reason(error):
    """A rejection reason: a ValueError's message, or any other exception's type and message."""
    text = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
    return text[:400]


def _round_fault(error):
    """True for failures of the validator rather than a body: its disk or files, or the GPU (a CUDA
    or out-of-memory error). These fail the whole round, which is retried; they never strike a body."""
    if isinstance(error, OSError | MemoryError):
        return True
    text = f"{type(error).__name__} {error}".lower()
    return isinstance(error, RuntimeError) and any(word in text for word in _GPU_FAULTS)


def _release_memory(error):
    """Drop what a failed grading still holds (the body's model and runner live on in the error's
    traceback frames) and empty the CUDA cache, so the chassis check runs on a clean GPU."""
    traceback.clear_frames(error.__traceback__)
    error.__traceback__ = None  # the frames still name their functions, and so their closures
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _rename(folder):
    from . import bodies

    return "strip-model" if any(k.startswith("model.") for k in bodies.load_index(folder)) else None


def _house(config, state, *, names, download, folder, scratch):
    """Resolve the house registry to body hashes, downloading each house body once.
    Returns (house body hashes, {name: reason} for entries skipped this round).

    An entry pinned with ``body_sha256`` must hash to it; an unpinned one (null, until the registry is
    filled) is identified by the hash of the body downloaded at its pinned revision. An entry that
    cannot be downloaded or hashed sits this round out; it never stops the round.
    """
    from . import bodies

    resolved, known = state.setdefault("house", {}), state["bodies"]
    house, failures = set(), {}
    for item in config["house"]:
        ref = f"{item['repo']}@{item['revision']}"
        sha = resolved.get(ref)
        if sha is None or sha not in known:
            claim = {k: item[k] for k in ("repo", "revision")}
            claim.update(sha256=item["body_sha256"], hotkey=None)
            partial = scratch / "house.partial"
            try:
                download(claim, partial)
                sha = bodies.body_hash(partial, names)
                if item["body_sha256"] not in (None, sha):
                    raise ValueError(f"house body {item['name']} differs from its pinned hash")
            except Exception as error:
                print(f"soup house: {item['name']} skipped ({type(error).__name__})", flush=True)
                failures[item["name"]] = _reason(error)
                shutil.rmtree(partial, ignore_errors=True)
                continue
            if folder(sha).exists():
                shutil.rmtree(partial)
            else:
                os.replace(partial, folder(sha))
            resolved[ref] = sha
            known[sha] = {
                "hotkey": None, "uid": None, "repo": item["repo"], "revision": item["revision"],
                "block": -1, "house": True, "solo": None, "name": item["name"],
            }  # fmt: skip
        house.add(sha)
    return house, failures


def _known_public(
    config, state, *, names, download, scratch, sketches, save=lambda: None, deadline=None,
    clock=time.time,
):  # fmt: skip
    """Resolve the pool's known-public list (public models that are not house ingredients) to
    ``soup_rates.rate`` ``known`` entries. Returns (entries, {name: reason} for entries skipped).

    Each pinned revision is downloaded through the body fetch path once (within
    ``KNOWN_PUBLIC_CAP_FACTOR`` times the pool's body cap), hashed, checked against
    its ``body_sha256`` when pinned, sketched with this validator's own seed and deleted; only the
    sketch (``sketches/``) and its key (``pool.json`` ``known_public``) are kept. A public body is
    never a pool body: a miner's re-upload of it is admitted and rated like any other body. A
    text-only checkpoint (no vision tower) has no body hash; it is keyed by its repo and revision
    and sketched on its language layers alone, so it cannot carry a pinned hash.

    Downloads stop once ``max_known_public_bytes_per_round`` is spent, separate from the miners'
    intake budget, and no new one starts after ``max_known_public_seconds_per_round`` or within
    ``KNOWN_PUBLIC_DEADLINE_RESERVE`` of the round ``deadline``, so intake and grading keep their
    time. Entries left over wait for a later round; this round's copy and scout checks use the
    entries resolved so far, and the skipped ones are logged and recorded. An entry that fails for its contents
    (a malformed file, a wrong pinned hash) is skipped until its pin changes; a transport error is
    retried next round. No entry ever fails the round.
    """
    from . import bodies

    resolved = state.setdefault("known_public", {})
    dead = state.setdefault("known_public_failed", {})
    budget = config.get("max_known_public_bytes_per_round", MAX_KNOWN_PUBLIC_BYTES_PER_ROUND)
    stop = clock() + config.get("max_known_public_seconds_per_round", KNOWN_PUBLIC_SECONDS)
    if deadline is not None:
        stop = min(stop, deadline - KNOWN_PUBLIC_DEADLINE_RESERVE)
    entries, failures, spent = [], {}, 0
    for item in config.get("known_public", []):
        name, pin = item["name"], item["body_sha256"]
        ref = f"{item['repo']}@{item['revision']}"
        done = resolved.get(ref)
        if done and pin in (None, done["body_sha256"]) and sketches.has(done["key"]):
            entries.append({
                "body_sha256": done["body_sha256"], "sketch": sketches(done["key"], None),
                "hotkey": None, "repo": item["repo"],
            })  # fmt: skip
            continue
        if ref in dead and dead[ref]["body_sha256"] == pin:
            failures[name] = dead[ref]["reason"]
            continue
        if spent >= budget:
            failures[name] = "waiting: this round's known-public download budget is spent"
            continue
        if clock() >= stop:
            print(f"soup known public: {name} waits for a later round (time)", flush=True)
            failures[name] = "waiting: this round's known-public time budget is spent"
            continue
        claim = {
            "repo": item["repo"], "revision": item["revision"], "sha256": pin, "hotkey": None,
            "max_bytes": KNOWN_PUBLIC_CAP_FACTOR * bodies.max_bytes(config["pool_id"]),
        }  # fmt: skip
        partial = scratch / "known.partial"
        try:
            try:
                download(claim, partial)
            finally:
                spent += _folder_bytes(partial)
            try:
                sha = bodies.body_hash(partial, names)
            except ValueError:
                if pin is not None:
                    raise ValueError(f"{name} has no full body to check its pinned hash") from None
                sha = None  # a text-only layout: keyed by repo and revision instead
            if pin not in (None, sha):
                raise ValueError(f"known public body {name} differs from its pinned hash")
            key = sha or "public-" + hashlib.sha256(ref.encode()).hexdigest()[:32]
            value = sketches(key, partial, any_layout=True)
        except (OSError, http.client.HTTPException) as error:  # retried next round
            print(f"soup known public: {name} skipped ({type(error).__name__})", flush=True)
            failures[name] = f"download failed: {_reason(error)}"[:400]
            continue
        except Exception as error:  # one broken entry must never abort the round
            print(f"soup known public: {name} skipped ({type(error).__name__})", flush=True)
            failures[name] = _reason(error)
            dead[ref] = {"body_sha256": pin, "reason": failures[name]}
            continue
        finally:
            shutil.rmtree(partial, ignore_errors=True)
        dead.pop(ref, None)
        resolved[ref] = {"key": key, "body_sha256": sha}
        save()  # a round cut short never downloads a resolved entry again
        entries.append({"body_sha256": sha, "sketch": value, "hotkey": None, "repo": item["repo"]})
    return entries, failures


def claim_key(claim):
    """A commitment's identity for failures that are not the weights' fault: (hotkey, repo, revision)."""
    return f"{claim['hotkey']}:{claim['repo']}@{claim['revision']}"


def _folder_bytes(path, pattern="*"):
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob(pattern) if p.is_file()) if path.exists() else 0


def _intake(
    state, snapshot, *, chassis, base, download, copies, folder, limits=None, progress=None,
    save=lambda progress: None, round_id=None, residual=None, week=(), recheck=None,
):  # fmt: skip
    """Admit new zilsb2 commitments in commitment order. Returns (new, rejected, refused, failed).

    Only failures of weights that hash to the committed hash (``bodies.WeightError``, copies) reject
    the hash itself (``rejected``, by hash, for good). Any other failure (owner file, licence, hash
    mismatch, unreadable files, a bad repo) fails only that commitment (``failed``, by
    ``claim_key``), so another hotkey committing the same hash is still evaluated. Transport errors
    are ``refused`` for this round only and retried next round.

    Claims run in commitment-block order, then hotkey. ``limits`` caps the bodies admitted
    (``max_new_per_round``), the claims downloaded, failed ones included (``max_claims_per_round``)
    and the bytes downloaded (``max_download_bytes_per_round``); later claims wait for the next
    round. Only a claim that downloaded weight bytes counts toward the claims cap, so dead repos
    cannot starve intake; a claim whose download fails in ``TRANSPORT_STRIKES`` separate rounds
    (``round_id``) is retired as failed (the claim, never the hash). ``residual(sha256, folder, *,
    soup)``, when given, measures an admitted body's share beyond the house bodies, listed models,
    soup and release (``soup_copies.base_residual``), kept as ``base_residual`` for its rate.
    ``week`` is the weekly soup's members (``weekly_soup``): an allowed base for ``copies`` and
    ``residual`` like tonight's soup, kept as ``admitted_week`` when it differs from it (ZIL-206).
    ``progress`` holds the outcome of each claim so far and is passed to ``save`` after every
    claim, so a round cut off by its deadline resumes without downloading a claim twice.
    """
    from . import bodies

    known, prior_rejected = state["bodies"], state["rejected"]
    prior_failed = state.setdefault("failed", {})
    claims, refused = [], {}
    for uid, item in snapshot.get("commitments", {}).items():
        if not str(item.get("data", "")).startswith(bodies.PREFIX + ":"):
            continue
        hotkey = snapshot.get("members", {}).get(str(uid))
        try:
            claim = bodies.parse_commitment(item["data"])
            if not isinstance(hotkey, str):
                raise ValueError("commitment uid is not in the round's roster")
        except ValueError as error:
            refused[str(uid)] = str(error)[:400]
            continue
        claims.append({**claim, "uid": int(uid), "hotkey": hotkey, "block": int(item["block"])})
    limits = limits or {}
    max_new = limits.get("max_new_per_round", MAX_NEW_PER_ROUND)
    max_claims = limits.get("max_claims_per_round", MAX_CLAIMS_PER_ROUND)
    max_bytes = limits.get("max_download_bytes_per_round", MAX_DOWNLOAD_BYTES_PER_ROUND)
    backoff_rounds = limits.get("failed_claim_backoff_rounds", FAILED_CLAIM_BACKOFF_ROUNDS)
    index = state.get("rounds", 0) + 1  # this round's number
    prior_backoff = state.setdefault("backoff", {})
    progress = progress or {}
    for name, empty in (("new", {}), ("rejected", {}), ("failed", {}), ("refused", {})):
        progress.setdefault(name, empty)
    progress.setdefault("done", [])
    progress.setdefault("claims", 0)
    progress.setdefault("bytes", 0)
    progress.setdefault("transient", {})
    progress.setdefault("explained", {})
    progress.setdefault("backoff", {})
    holds = progress.setdefault("holds", {})
    prior_transient = state.setdefault("transient", {})
    prior_explained = state.setdefault("explained", {})
    new, rejected, failed = progress["new"], progress["rejected"], progress["failed"]
    refused.update(progress["refused"])
    progress["refused"] = refused
    for claim in sorted(claims, key=lambda c: (c["block"], c["hotkey"], c["uid"])):
        hold = _hold(claim["sha256"], holds, state, index)
        if hold is not None and hold["hotkey"] != claim["hotkey"]:
            continue  # refused or taken over in _intake_claims
        if hold is not None:  # the holder, back after an eviction, keeps its place in line
            claim["block"] = min(claim["block"], hold["block"])
        holds[claim["sha256"]] = {
            "hotkey": claim["hotkey"], "block": claim["block"], "key": claim_key(claim),
            "seen": index,
        }  # fmt: skip
    save(progress)  # kept even when this round downloads no claim
    ordered = sorted(claims, key=lambda c: (c["block"], c["hotkey"], c["uid"]))
    ahead = _Prefetch(
        ordered, download, folder, limits.get("max_body_bytes", 0),
        eligible=lambda c: _settled_skip(c, known, new, prior_rejected, rejected, prior_failed,
                                         failed, progress, prior_backoff, index, backoff_rounds,
                                         prior_explained, state) is None,
        # Slots the current claim leaves under the new-body and claims caps: never run past them.
        slots=lambda: min(max_new - len(new), max_claims - progress["claims"]) - 1,
    )  # fmt: skip
    try:
        _intake_claims(
            ordered, ahead, state, known, new, rejected, failed, refused, progress, save, limits,
            prior_rejected, prior_failed, prior_backoff, prior_transient, prior_explained, index,
            max_new, max_claims, max_bytes, backoff_rounds, chassis, base, copies, folder,
            round_id, residual, week, recheck,
        )  # fmt: skip
    finally:
        ahead.close()
    return new, rejected, refused, failed


def _hold(sha, holds, state, index):
    """The hold on body hash `sha`: this round's, else the pool's while its holder last committed it
    within CLAIM_HOLD_ROUNDS rounds; None when no hotkey holds it."""
    hold = holds.get(sha) or state.get("holds", {}).get(sha)
    if hold is not None and index - hold["seen"] <= CLAIM_HOLD_ROUNDS:
        return hold
    return None


def _settled_skip(claim, known, new, prior_rejected, rejected, prior_failed, failed, progress,
                  prior_backoff, index, backoff_rounds, prior_explained, state):  # fmt: skip
    """Why intake would skip `claim` for a reason no later claim in this round can change, or None.
    Only claims with None are downloaded ahead; the loop still makes every decision itself."""
    sha, uid, key = claim["sha256"], str(claim["uid"]), claim_key(claim)
    if uid in progress["done"] or sha in known or sha in new:
        return "done or known"
    if sha in prior_rejected or sha in rejected or key in prior_failed or key in failed:
        return "rejected or failed"
    hold = _hold(sha, progress["holds"], state, index)
    if hold is not None and hold["hotkey"] != claim["hotkey"]:
        return "held by another hotkey"
    last = progress["backoff"].get(claim["hotkey"], prior_backoff.get(claim["hotkey"]))
    if last is not None and 0 < index - last <= backoff_rounds:
        return "backing off"
    if key in prior_explained or key in state.get("twins", {}):
        return "explained or twin"
    return None


class _Prefetch:
    """Downloads later claims in background threads, each into its own partial folder."""

    def __init__(self, ordered, download, folder, body_bytes, *, eligible, slots):
        self.ordered, self.download, self.folder = ordered, download, folder
        self.body_bytes, self.eligible, self.slots = body_bytes, eligible, slots
        self.started = {}  # uid -> (future, partial folder, sha)
        self.pool = None
        if PREFETCH_CLAIMS > 0:
            from concurrent.futures import ThreadPoolExecutor

            self.pool = ThreadPoolExecutor(max_workers=PREFETCH_CLAIMS)

    def partial(self, claim):
        return self.folder(claim["sha256"]).with_name(f".{claim['sha256']}.partial")

    def fill(self, current):
        """Start downloads of the claims after `current`, up to PREFETCH_CLAIMS in flight."""
        if self.pool is None:
            return
        position = next(i for i, c in enumerate(self.ordered) if c is current)
        busy = {sha for _, _, sha in self.started.values()} | {current["sha256"]}
        for claim in self.ordered[position + 1 :]:
            waiting = [u for u in self.started if u != str(current["uid"])]
            if len(waiting) >= min(PREFETCH_CLAIMS, self.slots()):
                return
            uid = str(claim["uid"])
            if uid in self.started or claim["sha256"] in busy or not self.eligible(claim):
                continue
            # Every download in flight may still grow to a full body.
            room = MIN_FREE_DISK_BYTES + self.body_bytes * (len(waiting) + 2)
            if free_disk_bytes(self.partial(claim).parent) < room:
                return
            future = self.pool.submit(self.download, claim, self.partial(claim))
            self.started[uid] = (future, self.partial(claim), claim["sha256"])
            busy.add(claim["sha256"])

    def prefetched(self, claim):
        return str(claim["uid"]) in self.started

    def fetch(self, claim, partial):
        """`claim`'s download into `partial`: the prefetched one if started, else run now."""
        self.fill(claim)
        entry = self.started.pop(str(claim["uid"]), None)
        if entry is None:
            self.download(claim, partial)
        else:
            entry[0].result()  # re-raises the download's own error

    def close(self):
        """Wait for downloads the loop never took and delete their files."""
        for future, partial, _ in self.started.values():
            future.cancel()
            try:
                future.result()
            except BaseException:  # noqa: BLE001 - a discarded download's failure is moot
                pass
            shutil.rmtree(partial, ignore_errors=True)
        self.started.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True)


def _intake_claims(
    ordered, ahead, state, known, new, rejected, failed, refused, progress, save, limits,
    prior_rejected, prior_failed, prior_backoff, prior_transient, prior_explained, index,
    max_new, max_claims, max_bytes, backoff_rounds, chassis, base, copies, folder, round_id,
    residual, week, recheck=None,
):  # fmt: skip
    from . import bodies

    for claim in ordered:
        sha, uid, key = claim["sha256"], str(claim["uid"]), claim_key(claim)
        if uid in progress["done"]:
            continue
        if sha in known or sha in new:
            if (known.get(sha) or new[sha])["hotkey"] != claim["hotkey"]:
                refused[uid] = "body committed first by another hotkey"
            continue
        if sha in prior_rejected or sha in rejected:
            refused[uid] = "body rejected in an earlier round"
            continue
        if key in prior_failed or key in failed:
            refused[uid] = "commitment failed in an earlier round"
            continue
        hold = _hold(sha, progress["holds"], state, index)
        if hold is not None and hold["hotkey"] != claim["hotkey"]:
            settled = (prior_failed, failed, prior_explained, progress["explained"],
                       state.get("twins", {}))  # fmt: skip
            if not any(hold["key"] in done for done in settled):
                refused[uid] = "body committed first by another hotkey"
                continue
            # The holder's own claim failed or was explained away (never the weights' fault): the
            # next committer takes the hash and is judged on its own.
            progress["holds"][sha] = {
                "hotkey": claim["hotkey"], "block": claim["block"], "key": key, "seen": index,
            }  # fmt: skip
        last = progress["backoff"].get(claim["hotkey"], prior_backoff.get(claim["hotkey"]))
        if last is not None and 0 < index - last <= backoff_rounds:
            refused[uid] = (
                f"the hotkey's last claim failed; it backs off until round {last + backoff_rounds + 1}"
            )
            continue
        earlier = {
            s: folder(s)
            for s, info in [*known.items(), *new.items()]
            if not info["house"] and info["hotkey"] != claim["hotkey"]
        }
        active = sorted(s for s in earlier if not {**known, **new}[s].get("pruned"))
        soup = tuple(s for s in state["members"] if s in known)
        weekly = week if sorted(week) != sorted(soup) else ()  # never the same base twice
        if key in prior_explained:
            if set(prior_explained[key]["earlier"]) <= set(active):
                # Retried once the claim changes or one of the bodies that explained it leaves the pool.
                refused[uid] = prior_explained[key]["reason"]
                continue
            if recheck is not None:
                checked = recheck(sha, earlier, soup=soup, week=weekly)
                reason, by = checked if isinstance(checked, tuple) else (checked, active)
                if reason == "explained by earlier":
                    refused[uid] = prior_explained[key]["reason"]
                    progress["explained"][key] = {
                        "reason": refused[uid],
                        "earlier": sorted(by) or active,
                    }
                    progress["done"].append(uid)
                    save(progress)
                    continue
        partner = state.get("twins", {}).get(key, {}).get("partner")
        if partner in known and not known[partner].get("pruned"):
            refused[uid] = state["twins"][key]["reason"]  # retried once the partner leaves
            continue
        if len(new) >= max_new:
            refused[uid] = "the round's new-body cap is reached; retried next round"
            continue
        if progress["claims"] >= max_claims:
            refused[uid] = "the round's claims cap is reached; retried next round"
            continue
        if progress["bytes"] >= max_bytes:
            refused[uid] = "the round's download budget is spent; retried next round"
            continue
        if not ahead.prefetched(claim) and free_disk_bytes(
            Path(folder(sha)).parent
        ) < MIN_FREE_DISK_BYTES + limits.get("max_body_bytes", 0):
            refused[uid] = "the validator's free disk is below its floor; retried next round"
            continue
        # Checked in a partial folder, so a failed claim never leaves files under the hash's name.
        partial = folder(sha).with_name(f".{sha}.partial")
        try:
            shutil.rmtree(folder(sha), ignore_errors=True)  # never trust files of an unknown hash
            try:
                ahead.fetch(claim, partial)
            finally:
                progress["bytes"] += _folder_bytes(partial)
            bodies.check_layout(partial, chassis)
            progress["claims"] += 1  # only a claim with a readable chassis layout uses a slot
            bodies.validate_body(
                partial, chassis, hotkey=claim["hotkey"], base=base, sha256=sha,
                max_bytes=limits.get("max_body_bytes"),
            )  # fmt: skip
            checked = (
                copies(sha, partial, earlier, soup=soup, week=weekly)
                if copies is not None
                else None
            )
            reason, by = checked if isinstance(checked, tuple) else (checked, active)
            measured = None
            if not reason and residual is not None:
                measured = residual(sha, partial, soup=soup, week=weekly)
            if reason == "explained by earlier":
                # A judgement on today's pool, not on the weights: never a hash ban.
                refused[uid] = f"copy: {reason}; retried when the claim changes or one of the "
                refused[uid] += "explaining bodies leaves the pool"
                progress["explained"][key] = {
                    "reason": refused[uid],
                    "earlier": sorted(by) or active,
                }
            elif reason:
                raise bodies.WeightError(f"copy: {reason}")
            else:
                os.replace(partial, folder(sha))
        except (OSError, http.client.HTTPException) as error:  # retried next round, a few times
            reason = f"download failed: {_reason(error)}"[:400]
            refused[uid] = progress["transient"][key] = reason
            progress["backoff"][claim["hotkey"]] = index
            if len({*prior_transient.get(key, {}), round_id}) >= TRANSPORT_STRIKES:
                failed[key] = f"{reason} ({TRANSPORT_STRIKES} rounds)"[:400]
        except bodies.WeightError as error:
            rejected[sha] = _reason(error)
        except Exception as error:  # one hostile body must never abort the round
            print(f"soup intake: commitment {key} failed ({type(error).__name__})", flush=True)
            failed[key] = refused[uid] = _reason(error)
            progress["backoff"][claim["hotkey"]] = index
        else:
            if key not in progress["explained"]:
                new[sha] = {
                    "hotkey": claim["hotkey"], "uid": claim["uid"], "repo": claim["repo"],
                    "revision": claim["revision"], "block": claim["block"], "house": False,
                    "solo": None,
                }  # fmt: skip
                if measured is not None:
                    new[sha]["base_residual"] = measured
                if soup:  # the soup a fine-tune of the soup started from
                    new[sha]["admitted_soup"] = list(soup)
                if weekly:  # the weekly soup, which a fine-tune may have started from instead
                    new[sha]["admitted_week"] = list(weekly)
        finally:
            shutil.rmtree(partial, ignore_errors=True)
        progress["done"].append(uid)
        save(progress)


def _previous_rounds(state_dir, ledger, round_id, wanted):
    """The ``wanted`` latest finished rounds before ``round_id`` that drew items, oldest first.

    Returns ([(round id, the cases it drew)] that can be pooled, {round id: reason} for rounds in
    that window that cannot be). Cases come from the round's own record
    (``rounds/<id>/subset-cases.json``), never from the bank, which may have dropped them since. A
    round that failed or was skipped has no items in the ledger, so it never enters the window.
    """
    if wanted < 1:
        return [], {}
    window = [(r, ids) for r, ids in ledger.rounds() if r != round_id and ids][-wanted:]
    usable, skipped = [], {}
    for previous, _ in window:
        path = Path(state_dir) / "rounds" / previous / "subset-cases.json"
        if not _ROUND_ID.fullmatch(previous) or not path.exists():
            skipped[previous] = "no recorded items"
            continue
        usable.append((previous, json.loads(path.read_text())))
    return usable, skipped


def _grading_seconds(cache, body_keys, soups, ids):
    """Estimated GPU seconds to finish grading ``body_keys`` (from their cached rows) and up to
    ``soups`` soups (assumed uncached) on ``ids``."""
    items, keys = soups * len(ids), soups
    for key in body_keys:
        missing = len(ids) - len(cache.get(key, ids))
        items, keys = items + missing, keys + (missing > 0)
    return round(items * ITEM_SECONDS + keys * KEY_SECONDS, 1)


def _decision_plan(
    state_dir, ledger, cache, *, round_id, bank, subset, requested, body_keys,
    deadline, clock,
):  # fmt: skip
    """The cases this round's seats and crown are scored on: this round's subset plus the cases
    up to ``requested`` - 1 earlier rounds drew, as they recorded them (``_previous_rounds``).

    Every body is scored on the same cases. An earlier case is dropped for all of them when the
    use ledger has retired it since, or when the current bank holds a different case under its id
    (cached rows are keyed by id). A case that has only left the bank is kept. With a
    ``deadline``, the most rounds whose estimated grading fits before it (less
    ``RESERVE_SECONDS``) are used; this round's own subset is always used, as with one round."""
    from .soup_publish import canonical_json

    previous, skipped = _previous_rounds(state_dir, ledger, round_id, requested - 1)
    retired, in_bank = ledger.retired(), {c["id"]: canonical_json(c) for c in bank}
    own = {c["id"]: c for c in subset}
    options = []
    for n in range(1, len(previous) + 2):
        extra = {}
        for _, cases in previous[len(previous) - (n - 1) :]:  # oldest first: the newest wins
            extra.update((c["id"], c) for c in cases if c["id"] not in own)
        kept = {
            i: c
            for i, c in extra.items()
            if i not in retired and in_bank.get(i, canonical_json(c)) == canonical_json(c)
        }
        chosen = [r for r, _ in previous[len(previous) - (n - 1) :]] + [round_id]
        cases = sorted({**own, **kept}.values(), key=lambda c: c["id"])
        options.append((chosen, cases, len(extra) - len(kept)))
    soups = (len(body_keys) - 1) + min(len(body_keys), MAX_MEMBERS) + 1  # trials, LOO, current
    estimates = {
        str(n): _grading_seconds(cache, body_keys, soups, [c["id"] for c in cases])
        for n, (_, cases, _) in enumerate(options, 1)
    }
    n, fallback = len(options), None
    if deadline is not None:
        left = deadline - clock() - RESERVE_SECONDS
        while n > 1 and estimates[str(n)] > left:
            n -= 1
        if n < len(options):
            fallback = (
                f"deadline: {len(options)} rounds needed about {estimates[str(len(options))]:.0f} s"
                f" of grading and {max(0, left):.0f} s were left; used {n}"
            )
    rounds, cases, dropped = options[n - 1]
    return {
        "requested": requested,
        "rounds": rounds,
        "items": len(cases),
        "dropped_items": dropped,
        "skipped": skipped,
        "fallback": fallback,
        "estimates": estimates,
        "cases": cases,
    }


def sketch_seed(config, state_dir):
    """This validator's private sketch seed: the configured ``sketch_seed``, else one generated once
    with ``os.urandom`` and kept in ``<state_dir>/sketch-seed``. Sketches are only compared locally,
    so validators need not share it, and it is never published (a known seed lets a copier steer a
    body's sketch away from the one it copies)."""
    if config.get("sketch_seed"):
        return bytes.fromhex(config["sketch_seed"])
    path = Path(state_dir) / "sketch-seed"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.unlink(missing_ok=True)
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(os.urandom(32).hex() + "\n")
        os.replace(partial, path)
    return bytes.fromhex(path.read_text().strip())


def split_secret(config, state_dir, round_id):
    """The round's private calibration-split secret: an HMAC of the round id under this validator's
    sketch seed, so the cases that fit each model's temperature change every round and no miner can
    know them in advance."""
    return hmac.new(
        sketch_seed(config, state_dir), b"calibration-split:" + round_id.encode(), hashlib.sha256
    ).digest()


SEED_CHANGED = (
    "the sketch_seed differs from the one this pool's sketches were made with; sketches of pruned "
    "bodies cannot be remade, so every copy check would be wrong. Restore the original sketch_seed "
    "(or base-pools/<pool>/soup/sketch-seed): it must never change once set"
)


def sketch_tag(seed):
    return hashlib.sha256(seed).hexdigest()[:16]


class _Sketches:
    """Body sketches (``soup_copies.sketch``) under one fixed per-pool seed, cached on disk by body
    hash, each file holding the tag of the seed it was made with."""

    def __init__(self, root, base, names, seed):
        self.root, self.base, self.names, self.seed = Path(root), base, names, seed
        self.tag = sketch_tag(seed)

    def has(self, sha):
        return (self.root / f"{sha}.npz").exists()

    def __call__(self, sha, folder, *, trusted=False, any_layout=False):
        import numpy as np

        from . import soup_copies

        path = self.root / f"{sha}.npz"
        if path.exists():
            with np.load(path) as stored:
                if str(stored["tag"]) != self.tag:
                    raise ValueError(SEED_CHANGED)
                return stored["sketch"]
        value = soup_copies.sketch(
            folder, self.base, self.names, seed=self.seed, trusted=trusted, any_layout=any_layout
        )
        self.root.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{sha}.partial.npz")
        np.savez(partial, sketch=value, tag=np.array(self.tag))
        os.replace(partial, path)
        return value


def run(
    config,
    state_dir,
    *,
    round_id,
    snapshot,
    block_hash,
    bank,
    ledger,
    cache,
    runner_for,
    fetch_body,
    chassis,
    base=None,
    copies=None,
    twins=None,
    rates=None,
    bases=None,
    bank_source=None,
    deadline=None,
    listed=None,
    clock=time.time,
):
    """One soup round for one pool. Returns the private round record (also written to disk).

    ``config`` is the validated soup pool entry plus ``pool_id``, with ``house`` resolved to the
    registry list ({name, repo, revision, body_sha256 or null}) and an optional ``sketch_seed``
    (hex; see ``sketch_seed``). ``snapshot`` is the frozen chain view ({"members": {uid: hotkey},
    "commitments": {uid: {"block", "data"}}}) holding only commitments made before the seed block.
    ``block_hash`` is the seed block's hash. ``ledger`` is a ``soup_exam.UseLedger``, ``cache`` a
    ``soup_grade.PredictionCache``. ``runner_for(folder)`` returns a ``soup_grade`` runner for a body
    or soup folder. ``fetch_body(claim, dest)`` downloads a body repo at its revision into ``dest``
    and returns it. ``chassis`` is the pinned parent folder; ``base`` the vendor (Qwen) parent.

    Hooks, each defaulting to ``soup_copies``/``soup_rates`` when ``base`` is given:
    ``copies(sha256, folder, earlier, *, soup) -> reason | None`` rejects a weight-level copy of an
    earlier body by another hotkey (``earlier`` = {sha256: folder}) or of the current soup (``soup`` =
    its member hashes) before screening; ``twins(rows, other_rows) -> bool`` rejects a behavioural
    twin of a pool body on the screen items (default ``soup_copies.is_twin``);
    ``bases(sha256, *, soup) -> {base: share}`` splits a body's change over the allowed bases for
    fine-tune credit (``fine_tune_bases``; default ``soup_copies.base_shares``, none without
    ``base``);
    ``rates(sha256, info, house) -> 0.0 | 0.25 | 1.0`` sets each pool body's pay rate (default
    ``soup_rates.rate`` against the house sketches, the body's ``base_residual`` and the sketches
    of the pool's ``known_public`` list (``_known_public``), whose re-uploads are scouts'; without
    ``base``, house 0.0 and others 1.0). The release is the chassis's own body (the pool's served
    model), so the default checks treat the house bodies, the current soup and the chassis body
    as allowed bases.

    ``bank_source`` (``soup_current.prepare``'s record of where the subset's items came from) is
    stored in the private round record when given.

    Seats, contributions and the crown are scored on the items of this round and of up to
    ``decision_rounds`` - 1 earlier rounds (``_decision_plan``); ``deadline`` (a ``clock()`` time,
    None for none) lowers that number when the grading would not fit. The use ledger counts only
    this round's own subset.

    With a weekly soup (``weeks/week.json``), ``listed(repo, revision)`` checks each paid seat's body
    is still public (``soup_week.closed_seats``; default ``commitments.revision_files``).

    State lives under ``state_dir``: ``pool.json`` (known bodies, rejections, members), ``bodies/``,
    ``sketches/``, ``rounds/<round_id>/`` (subset, intake, private and public records, the final
    soup) and ``decision.json`` (the latest public record). The ledger is written last, so a crashed
    round reruns from its cached predictions and is recorded once.
    """
    from . import (
        bodies,
        d3,
        models,
        soup,
        soup_copies,
        soup_exam,
        soup_grade,
        soup_rates,
        soup_report,
    )

    if not isinstance(round_id, str) or not _ROUND_ID.fullmatch(round_id):
        raise ValueError("round_id must be a safe name")
    state_dir = Path(state_dir)
    round_dir = state_dir / "rounds" / round_id
    if (round_dir / "private.json").exists():
        return _finish(state_dir, round_dir, ledger)
    pool_id = config["pool_id"]
    model = config["model"]
    model = model if isinstance(model, str) else models.validate_spec(model)
    seed = round_seed(block_hash, pool_id)
    scoring = config.get("scoring", soup_grade.DEFAULT_SCORING)
    if scoring not in soup_grade.SCORINGS:
        raise ValueError("soup scoring must be one of " + ", ".join(soup_grade.SCORINGS))
    secret = None if scoring == "argmax" else split_secret(config, state_dir, round_id)
    temperatures = {}  # (body or soup, case set) -> fitted temperature
    categories = {}  # body or "soup" -> its latest category scores, for the miners' reports

    def exam_score(cases, rows, key=None):
        """The pool's scoring of one graded model's raw rows (see ``soup_grade.evaluate``)."""
        result = soup_grade.evaluate(cases, rows, scoring=scoring, secret=secret)
        if key is not None:
            temperatures[key] = result["temperature"]
            categories[key] = {c: 100 * v for c, v in result["metrics"]["categories"].items()}
        return result["score"]

    bank_key = bank_sha256(bank)
    # Cached rows are scoped to the bank and the chassis profile (model id and pinned answer layer),
    # so a profile change never reuses rows graded on another chassis.
    scope = f"{bank_key[:16]}-{model}-{d3.pins(model)['files'][soup.READOUT][:12]}"
    scratch = state_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    (state_dir / "bodies").mkdir(parents=True, exist_ok=True)
    names = list(bodies.load_index(chassis, trusted=True))

    def folder(sha):
        return state_dir / "bodies" / sha

    def download(claim, dest):
        shutil.rmtree(dest, ignore_errors=True)
        return Path(fetch_body(claim, dest) or dest)

    by_id = {c["id"]: c for c in bank}
    if (round_dir / "subset.json").exists():
        subset = [by_id[i] for i in json.loads((round_dir / "subset.json").read_text())]
    else:
        size = config.get("subset_size", SUBSET_SIZE)
        retired = ledger.retired()
        if sum(c["id"] not in retired for c in bank) < size:
            # Recorded with no items, so the round is not retried; the last decision keeps paying.
            print(
                f"soup round {round_id} skipped: the round bank has too few unretired items",
                flush=True,
            )
            ledger.record(round_id, [])
            return None
        subset = soup_exam.subset(bank, seed, size, exclude=retired)
        _write_json(round_dir / "subset.json", [c["id"] for c in subset])
    if not (round_dir / "subset-cases.json").exists():
        # The cases as drawn, so later rounds can pool them after they leave the bank.
        _write_json(round_dir / "subset-cases.json", subset)
    ids = [c["id"] for c in subset]

    state = _read_json(
        state_dir / "pool.json", {"bodies": {}, "rejected": {}, "members": [], "soup": None}
    )
    house, house_failures = _house(
        config, state, names=names, download=download, folder=folder, scratch=scratch
    )
    _write_json(state_dir / "pool.json", state)
    known = state["bodies"]
    known_failures = {}

    sketch = None
    recheck = None
    if base is not None:
        sketches = _Sketches(state_dir / "sketches", base, names, sketch_seed(config, state_dir))
        if state.setdefault("sketch_tag", sketches.tag) != sketches.tag:
            raise ValueError(SEED_CHANGED)  # at startup, never as a silent failure of every claim
        _write_json(state_dir / "pool.json", state)

        def sketch(sha):
            return sketches(sha, folder(sha))

        # The release is the chassis's body; its sketch is keyed by the pinned files, so a new
        # release (a new pinned parent) is sketched once.
        pinned = hashlib.sha256(json.dumps(d3.pins(model)["files"], sort_keys=True).encode())
        release_key = f"release-{pinned.hexdigest()[:32]}"

        def release():
            return sketches(release_key, chassis, trusted=True)

        def soup_sketch(soup):
            members = [sketch(s) for s in soup]
            return sum(members) / len(members) if members else None

        def residual(sha, body, *, soup, week=()):
            # Listed public models count as bases, so a mix of the soup and one is not a trainer's.
            return soup_copies.base_residual(
                sketches(sha, body),
                house=[*(sketch(s) for s in sorted(house)), *(e["sketch"] for e in public)],
                soup=soup_sketch(soup),
                release=release(),
                week=soup_sketch(week),
            )

        public = []
        if rates is None or copies is None:
            # Public models other than the house ones, resolved before intake: a re-upload of one
            # earns the scout rate and a fine-tune of one is a fine-tune of an allowed base.
            def save_state():
                _write_json(state_dir / "pool.json", state)

            public, known_failures = _known_public(
                config, state, names=names, download=download, scratch=scratch,
                sketches=sketches, save=save_state, deadline=deadline, clock=clock,
            )  # fmt: skip
            save_state()

        if copies is None:

            def copies(sha, body, earlier, *, soup, week=()):
                active = {s: sketch(s) for s in earlier if not known.get(s, {}).get("pruned")}
                target = sketches(sha, body)
                kwargs = {
                    "soup": soup_sketch(soup),
                    "week": soup_sketch(week),
                    "release": release(),
                    "house": [sketch(s) for s in sorted(house)],
                    "public": [entry["sketch"] for entry in public],
                    "others_max": config.get("others_max", OTHERS_MAX),
                }
                reason = soup_copies.is_copy(
                    target,
                    [sketch(s) for s in earlier],
                    # Explained shares count only earlier bodies still in the pool.
                    explained=list(active.values()),
                    **kwargs,
                )
                if reason == "explained by earlier":
                    return reason, soup_copies.explaining_bodies(target, active, **kwargs)
                return reason

            def recheck(sha, earlier, *, soup, week=()):
                if not sketches.has(sha):
                    return None
                return copies(sha, None, earlier, soup=soup, week=week)

        if rates is None:

            def rates(sha, info, house):
                return soup_rates.rate(
                    sha,
                    sketch(sha),
                    house=house,
                    known=public,
                    hotkey=info["hotkey"],
                    house_sketches=[sketch(s) for s in sorted(house)],
                    house_mix_max=config.get("house_mix_max", soup_rates.HOUSE_MIX_MAX),
                    base_residual=info.get("base_residual"),
                )

        if bases is None:

            def bases(sha, *, soup, week=()):
                named = {f"house:{h}": sketch(h) for h in sorted(house)}
                named.update(
                    (f"public:{e['repo']}", e["sketch"])
                    for e in public
                    if e.get("body_sha256") not in house
                )
                if soup:
                    named["soup"] = soup_sketch(soup)
                if week:
                    named["week"] = soup_sketch(week)
                named["release"] = release()
                return soup_copies.base_shares(sketch(sha), named)

    else:
        residual = None
    twins = soup_copies.is_twin if twins is None else twins
    rates = rates or default_rate

    intake = _read_json(round_dir / "intake.json", None)
    if intake is None:
        limits = {
            k: config[k]
            for k in (
                "max_new_per_round",
                "max_claims_per_round",
                "max_download_bytes_per_round",
                "failed_claim_backoff_rounds",
            )
            if k in config
        }
        limits["max_body_bytes"] = bodies.max_bytes(pool_id)  # each pool's own body size
        new, rejected, refused, failed = _intake(
            state, snapshot, chassis=chassis, base=base, download=download, copies=copies,
            folder=folder, limits=limits, round_id=round_id, residual=residual,
            week=weekly_soup(state_dir, known), recheck=recheck,
            progress=_read_json(round_dir / "intake-progress.json", None),
            save=lambda progress: _write_json(round_dir / "intake-progress.json", progress),
        )  # fmt: skip
        intake = {"new": new, "rejected": rejected, "refused": refused, "failed": failed}
        done = _read_json(round_dir / "intake-progress.json", {})
        intake["transient"] = done.get("transient", {})
        intake["explained"] = done.get("explained", {})
        intake["backoff"] = done.get("backoff", {})
        intake["holds"] = done.get("holds", {})
        _write_json(round_dir / "intake.json", intake)
    known.update(intake["new"])
    state["rejected"].update(intake["rejected"])
    state.setdefault("failed", {}).update(intake["failed"])
    for key, reason in intake.get("transient", {}).items():
        state.setdefault("transient", {}).setdefault(key, {})[round_id] = reason
    state.setdefault("explained", {}).update(intake.get("explained", {}))
    state.setdefault("backoff", {}).update(intake.get("backoff", {}))
    holds = state.setdefault("holds", {})
    holds.update(intake.get("holds", {}))
    for sha in list(holds):  # an admitted or banned hash, or one whose hold lapsed, needs none
        if (
            sha in known
            or sha in state["rejected"]
            or _hold(sha, {}, state, state.get("rounds", 0) + 1) is None
        ):
            del holds[sha]
    _write_json(state_dir / "pool.json", state)
    rejected = dict(intake["rejected"])

    def order(sha):
        info = known[sha]
        return (info["block"], -1 if info["uid"] is None else info["uid"], sha)

    def body_key(sha):
        return f"{sha[:32]}-{scope}"

    def built(name, sources, use):
        """``use(runner)`` on the soup of ``sources`` ([(folder, rename)]) built on the chassis as a
        d3 candidate in scratch, deleted afterwards. Every grading goes through here, so no runner
        ever loads a raw body or chassis folder (they have no candidate metadata)."""
        out = scratch / name
        shutil.rmtree(out, ignore_errors=True)
        try:
            soup.build(out, chassis, sources, model=model)
            return use(runner_for(out))
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def graded(key, cases, sources):
        """Rows for `cases` under `key`. Missing rows grade the soup of `sources` built once on the
        chassis (a one-member soup is that body as a d3 candidate), cached every `GRADE_CHUNK`
        items."""
        have = cache.get(key, [c["id"] for c in cases])
        missing = [c for c in cases if c["id"] not in have]
        if missing:

            def run_missing(runner):
                for start in range(0, len(missing), GRADE_CHUNK):
                    soup_grade.grade(key, missing[start : start + GRADE_CHUNK], cache, runner)

            built(key, sources, run_missing)
            have = cache.get(key, [c["id"] for c in cases])
        return [have[c["id"]] for c in cases]

    def members_of(names):
        """Build sources for soup ingredients: bodies, and the bases a fine-tune is credited
        against (the release, or a kept copy of an admission soup)."""
        sources = []
        for name in names:
            if name == "release":
                sources.append((chassis, None))
            elif name.startswith("admission-"):
                sources.append((state_dir / "admission" / name.removeprefix("admission-"), None))
            else:
                sources.append((folder(name), _rename(folder(name))))
        return sources

    def grade(sha, cases):
        return graded(body_key(sha), cases, members_of((sha,)))

    chassis_body = [(chassis, None)]  # the chassis's own body, built like any other

    failures, checked = {}, []

    def strike(sha, stage, error):
        """A body failed grading. A GPU or disk fault, or a chassis that cannot grade either, fails
        the round instead; otherwise the body sits this round out (``_finish`` bans it after
        ``GRADE_STRIKES`` such rounds)."""
        if _round_fault(error):
            raise error
        if not checked:
            _release_memory(error)
            try:
                built("chassis-check", chassis_body, lambda runner: runner(subset[:1]))
            except Exception as chassis_error:
                raise RuntimeError(
                    f"the chassis cannot grade either ({type(chassis_error).__name__}); "
                    "the round is retried"
                ) from error
            checked.append(True)
        print(f"soup {stage}: body {sha} failed grading ({type(error).__name__})", flush=True)
        failures[sha] = _reason(error)

    screen_ids = set(soup_grade.screen_subset(subset, seed, config.get("screen_size", SCREEN_SIZE)))
    screen_cases = [c for c in subset if c["id"] in screen_ids]
    max_pool = config.get("max_pool", MAX_POOL)
    incumbents = list(dict.fromkeys([s for s in state["members"] if s in known] + sorted(house)))
    solo = {}
    for sha in incumbents[:max_pool]:  # graded first, so twin checks read their rows from the cache
        try:
            solo[sha] = exam_score(subset, grade(sha, subset), sha)
        except Exception as error:
            strike(sha, "solo", error)
    # New bodies, and bodies admitted earlier that have not been graded yet (an earlier failure).
    candidates = set(intake["new"]) | {
        s
        for s, info in known.items()
        if not info["house"] and info["solo"] is None and not info.get("pruned")
        if s not in rejected and s not in solo
    }
    screened, screen, scored, twinned = [], {}, {}, {}
    for sha in sorted(candidates, key=order):
        try:
            rows = grade(sha, subset)  # the whole subset once; the screen reads its own items
            by_id = {r["id"]: r for r in rows}
            screen_rows = [by_id[c["id"]] for c in screen_cases]
            others = [  # a hotkey's newer body may behave like its own earlier one
                o
                for o in [*solo, *screened]
                if known[o]["hotkey"] is None or known[o]["hotkey"] != known[sha]["hotkey"]
            ]
            partner = next((o for o in others if twins(screen_rows, grade(o, screen_cases))), None)
            if partner is not None:
                # A judgement on today's pool, not on the weights: the claim is refused, never the
                # hash, and is retried when re-committed or once the partner leaves the pool.
                twinned[sha] = {
                    "key": claim_key(known[sha]),
                    "partner": partner,
                    "reason": f"behavioural twin of pool body {partner}; retried when the claim"
                    " changes or that body leaves the pool",
                }
                continue
            screen[sha] = soup_grade.screen_score(screen_cases, screen_rows)
            score = exam_score(subset, rows, sha)
        except Exception as error:
            strike(sha, "screen", error)
            continue
        screened.append(sha)
        scored[sha] = score
    past = [
        s
        for s, info in known.items()
        if s not in solo and s not in screen and s not in rejected and s not in failures
        if not info["house"] and info["solo"] is not None and not info.get("pruned")
    ]
    ranked = list(solo) + sorted(screened, key=lambda s: (-screen[s], order(s)))
    ranked += sorted(past, key=lambda s: (-known[s]["solo"], order(s)))
    for sha in dict.fromkeys(ranked):
        if len(solo) >= max_pool:
            break
        if sha in solo:
            continue
        if sha in scored:
            solo[sha] = scored[sha]
            continue
        try:
            solo[sha] = exam_score(subset, grade(sha, subset), sha)
        except Exception as error:
            strike(sha, "solo", error)
    plan = _read_json(round_dir / "decision-items.json", None)
    if plan is None:  # chosen once, so a resumed round scores on the same items
        plan = _decision_plan(
            state_dir, ledger, cache, round_id=round_id, bank=bank,
            subset=subset, requested=config.get("decision_rounds", DECISION_ROUNDS),
            body_keys=[body_key(s) for s in solo], deadline=deadline, clock=clock,
        )  # fmt: skip
        _write_json(round_dir / "decision-items.json", plan)
    decision_cases = subset
    if len(plan["rounds"]) > 1:
        decision_cases = plan["cases"]
        for sha in list(solo):  # rescored on the pooled items; cached rows are never regraded
            try:
                solo[sha] = exam_score(decision_cases, grade(sha, decision_cases), sha)
            except Exception as error:
                del solo[sha]
                strike(sha, "solo", error)
    pool = list(solo)
    if not pool:
        raise ValueError("soup pool has no bodies")

    soup_keys = set()

    def soup_key(members):
        digest = hashlib.sha256("+".join(members).encode()).hexdigest()
        key = f"soup-{digest[:32]}-{scope}"
        soup_keys.add(key)
        return key

    def soup_rows(members, items):
        if len(members) == 1:
            return grade(members[0], items)
        return graded(soup_key(members), items, members_of(members))

    scores = {}

    def evaluate(members):
        members = tuple(sorted(members))
        if len(members) == 1:
            return solo[members[0]]
        if members not in scores:
            rows = soup_rows(members, decision_cases)
            scores[members] = exam_score(decision_cases, rows)
        return scores[members]

    # The crown bar: the current (previous round's) soup on the decision items, if one exists.
    # If it cannot be graded the crown burns this round; only a GPU or disk fault fails the round.
    current = tuple(sorted(s for s in state["members"] if s in known))
    soup_bar, bar_missing = None, False
    if current:
        try:
            soup_bar = evaluate(current)
        except Exception as error:
            if _round_fault(error):
                raise
            print(
                f"soup round: the current soup cannot be graded ({type(error).__name__})",
                flush=True,
            )
            bar_missing = True

    def stop(trial, before):
        """Grade a trial soup slice by slice in one build (see ``EARLY_STOP_SLICES``). Returns the
        slice result that stopped it, or None once it is graded in full."""
        key, ids = soup_key(trial), [c["id"] for c in decision_cases]
        if len(cache.get(key, ids)) == len(ids):
            return None  # graded on an earlier attempt: nothing left to save
        bar = {r["id"]: r for r in soup_rows(before, decision_cases)}
        verdict = []

        def fill(runner, cases):
            have = cache.get(key, [c["id"] for c in cases])
            missing = [c for c in cases if c["id"] not in have]
            for start in range(0, len(missing), GRADE_CHUNK):
                soup_grade.grade(key, missing[start : start + GRADE_CHUNK], cache, runner)
            have = cache.get(key, [c["id"] for c in cases])
            return [have[c["id"]] for c in cases]

        def staged(runner):
            for fraction in EARLY_STOP_SLICES:
                part = soup_grade.first_slice(decision_cases, seed, fraction)
                if len(part) == len(decision_cases):
                    break  # families too small to slice: grade in full, as without early stop
                rows = fill(runner, part)
                try:
                    got = soup_grade.paired(
                        part, [bar[c["id"]] for c in part], rows, secret=secret,
                        resamples=EARLY_STOP_RESAMPLES, seed=int.from_bytes(seed[:8], "big"),
                        over=MARGIN - _EPS,
                    )  # fmt: skip
                except ValueError:
                    continue  # a slice too thin to score (one label only in a family)
                if got["ahead"] <= EARLY_STOP_SHARE:
                    verdict.append({"gain": got["difference"], "items": len(part)})
                    return
            fill(runner, decision_cases)

        built(key, members_of(trial), staged)
        return verdict[0] if verdict else None

    early = config.get("early_stop", False) and scoring == "calibrated_brier"
    members, trace = greedy(solo, evaluate, order_key=order, stop=stop if early else None)
    whole = current if len(current) == len(state["members"]) else ()  # never a part of it
    members, kept = keep_current(
        members, current=whole, soup_bar=soup_bar, solo=solo, evaluate=evaluate
    )
    if kept is not None:
        trace.append(kept)

    def chassis_score():
        key = f"chassis-{soup.soup_hash(chassis)[:32]}-{scope}"
        return exam_score(decision_cases, graded(key, decision_cases, chassis_body))

    baseline = chassis_score() if len(members) == 1 else None
    rate_map = {sha: rates(sha, known[sha], house) for sha in pool}
    gated, stand_ins = {}, {}
    if bases is None:
        contributions = leave_one_out(members, evaluate, baseline=baseline)
    else:
        # A body's soup base is the soup it was admitted against, never one built from it.
        started = {sha: admission_soup(known[sha], known) for sha in pool if sha not in house}
        weekly = {sha: admission_week(known[sha], known) for sha in started}
        named, scouts = fine_tune_bases(
            {sha: bases(sha, soup=started[sha], week=weekly[sha]) for sha in started}, house
        )
        for sha in scouts:
            rate_map[sha] = min(rate_map[sha], SCOUT_RATE)

        def admission_copy(soup_members):
            """The ingredient name of the kept copy of an admission soup, built on first need: from
            its bodies' folders, or for a body pruned since, from its committed revision. None if
            it cannot be built this round."""
            key = admission_key(soup_members)
            dest = state_dir / "admission" / key
            if dest.exists():
                return f"admission-{key}"
            if not soup_members or free_disk_bytes(state_dir) < MIN_FREE_DISK_BYTES:
                return None
            partial, fetched = scratch / f"admission-{key}", []
            try:
                for sha in soup_members:
                    if not folder(sha).exists():
                        path = scratch / f"refetch-{sha}"
                        fetched.append(path)
                        download({**known[sha], "sha256": sha}, path)
                        bodies.validate_body(
                            path, chassis, hotkey=known[sha]["hotkey"], base=base, sha256=sha,
                            trusted=known[sha]["house"],
                        )  # fmt: skip
                shutil.rmtree(partial, ignore_errors=True)
                soup.build(
                    partial,
                    chassis,
                    [
                        (path, _rename(path))
                        for path in (
                            folder(s) if folder(s).exists() else scratch / f"refetch-{s}"
                            for s in soup_members
                        )
                    ],
                    model=model,
                )
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(partial, dest)
            except Exception as error:
                if _round_fault(error):
                    raise
                print(
                    f"soup round: admission soup {key} cannot be built ({type(error).__name__})",
                    flush=True,
                )
                return None
            finally:
                shutil.rmtree(partial, ignore_errors=True)
                for path in fetched:
                    shutil.rmtree(path, ignore_errors=True)
            return f"admission-{key}"

        def ingredient(sha, name):
            """The soup ingredient that stands for base ``name`` of body ``sha`` (None: none can)."""
            if name == "release":
                return name
            if name.startswith("house:"):
                body = name.removeprefix("house:")
                return body if body in solo else None
            soup_members = weekly[sha] if name == "week" else started[sha]
            if len(soup_members) == 1 and soup_members[0] in solo:
                return soup_members[0]
            return admission_copy(soup_members)

        # Every fine-tune in the pool, seated or not: the copy of a soup is made while its bodies
        # are still on disk.
        stand_ins = {sha: [ingredient(sha, name) for name in named[sha]] for sha in named}

        def base_score(ingredients):
            try:
                if ingredients == ("release",):
                    return chassis_score()
                if len(ingredients) == 1 and ingredients[0] not in solo:
                    key = soup_key(ingredients)
                    rows = graded(key, decision_cases, members_of(ingredients))
                    return exam_score(decision_cases, rows)
                return evaluate(ingredients)
            except Exception as error:
                if _round_fault(error):
                    raise
                print(f"soup round: a base cannot be graded ({type(error).__name__})", flush=True)
                return None

        contributions, unscored = base_contributions(
            members, evaluate, stand_ins, base_score=base_score, baseline=baseline
        )
        gated = dict.fromkeys(unscored, "its base could not be scored this round")
    # A gated member keeps its place in the soup; its seat burns, like a house ingredient's.
    paid_rates = {**rate_map, **dict.fromkeys(gated, HOUSE_RATE)}
    seats = seat_weights(members, contributions, paid_rates)
    week_path, week, closed, joins = state_dir / "weeks" / "week.json", None, None, None
    if week_path.exists():  # a seated body must stay public for its week (ZIL-205)
        from . import commitments, soup_week

        week = json.loads(week_path.read_text())
        fields = ("hotkey", "body_sha256", "rate", "contribution", "seat_weight")
        week = {
            "week_id": week["week_id"],
            "round_id": week["round_id"],
            "members": [{k: m[k] for k in fields} for m in week["members"]],
        }  # the miners' reports read it
        closed = soup_week.closed_seats(
            week,
            state["bodies"],
            listed or commitments.revision_files,
            state.get("closed"),
        )
        # Only with a weekly soup: a body that joined before then was paid by its nightly seat.
        joins = join_weights(
            members,
            previous=state["members"],
            paid=state.get("joined", []),
            rates=paid_rates,
            contributions=contributions,
        )
    crown = (
        {}
        if bar_missing
        else crown_weight(solo, rate_map, house, soup_score=soup_bar, order_key=order)
    )

    # The final soup on the decision items, for the miners' reports (cached rows, no grading).
    soup_score = exam_score(decision_cases, soup_rows(members, decision_cases), "soup")
    rows = soup_rows(members, subset)  # published predictions and scores: this round's subset
    scored = soup_grade.evaluate(subset, rows, scoring=scoring, secret=secret)
    metrics, temperature = scored["metrics"], scored["temperature"]
    # The released soup carries the temperature fitted on this round's held-apart cases, so d3
    # serves calibrated probabilities. Grading builds stay at 1.0 (raw rows are what is cached).
    final = round_dir / "soup"
    if not final.exists():
        partial = scratch / f"final-{round_id}"
        shutil.rmtree(partial, ignore_errors=True)
        soup.build(
            partial,
            chassis,
            [(folder(s), _rename(folder(s))) for s in members],
            model=model,
            temperature=temperature,
        )
        os.replace(partial, final)
    elif models.temperature(final) != temperature:  # a round resumed after the build
        models.set_temperature(final, temperature)
    crown_body = next(iter(crown), None)
    private = {
        "round_id": round_id,
        "pool_id": pool_id,
        "seed": seed.hex(),
        "block_hash": block_hash,
        "bank_sha256": bank_key,
        "subset_ids": ids,
        "decision": {k: v for k, v in plan.items() if k != "cases"},
        "decision_ids": [c["id"] for c in plan["cases"]],
        "members": [
            {
                "hotkey": known[s]["hotkey"],
                "body_sha256": s,
                "rate": rate_map[s],
                "contribution": contributions[s],
                "seat_weight": seats.get(s, 0.0),
            }
            for s in members
        ],
        **(
            {}
            if joins is None
            else {
                "joins": [
                    {
                        "hotkey": known[s]["hotkey"],
                        "body_sha256": s,
                        "rate": paid_rates[s],
                        "weight": w,
                    }
                    for s, w in joins.items()
                ]
            }
        ),  # fmt: skip
        "crown": None
        if crown_body is None
        else {
            "hotkey": known[crown_body]["hotkey"],
            "body_sha256": crown_body,
            "rate": rate_map[crown_body],
            "weight": crown[crown_body],
        },
        "category_scores": {c: 100 * v for c, v in metrics["categories"].items()},
        "family_scores": {f: 100 * v["skill"] for f, v in metrics["families"].items()},
        "predictions": rows,
        "scoring": scoring,
        "temperature": temperature,
        "solo_temperatures": {sha: temperatures[sha] for sha in solo},
        "soup_sha256": soup.soup_hash(final),
        "pool": pool,
        "solo": solo,
        "solo_categories": {sha: categories[sha] for sha in solo},
        "soup_score": soup_score,
        "soup_categories": categories["soup"],
        "screen": screen,
        "rates": rate_map,
        "gated": gated,
        "fine_tunes": stand_ins,
        "trace": trace,
        "soup_bar": soup_bar,
        "rejected": rejected,
        "grade_failures": failures,
        "twins": twinned,
        "house_failures": house_failures,
        "known_public_failures": known_failures,
        "refused": intake["refused"],
        "failed": intake["failed"],
        "new": sorted(intake["new"]),
        "soup_keys": sorted(soup_keys),
        "round_index": state.get("rounds", 0) + 1,
        **({"week": week, "closed": closed} if week is not None else {}),
        **({"bank_source": bank_source} if bank_source is not None else {}),
    }
    owners = {sha: info["hotkey"] for sha, info in known.items() if not info.get("pruned")}
    reports = soup_report.build(private, soup_report.claims(snapshot), owners)
    _write_json(round_dir / soup_report.FILE, reports)
    _write_json(round_dir / "private.json", private)
    return _finish(state_dir, round_dir, ledger)


def _finish(state_dir, round_dir, ledger):
    """Publish a graded round: public record, pool state, decision, then the ledger (idempotent)."""
    from . import soup_publish

    private = json.loads((round_dir / "private.json").read_text())
    public = soup_publish.public_record(private)
    _write_json(round_dir / "public.json", public)
    state = _read_json(
        state_dir / "pool.json", {"bodies": {}, "rejected": {}, "members": [], "soup": None}
    )
    state["members"] = [m["body_sha256"] for m in private["members"]]
    joined = {j["body_sha256"] for j in private.get("joins", [])}
    if "closed" in private:
        state["closed"] = private["closed"]
    state["joined"] = sorted(set(state.get("joined", [])) | joined)  # each body paid once
    for sha, score in private["solo"].items():
        state["bodies"][sha]["solo"] = score
    new = set(private["new"])
    banned = dict(private["rejected"])
    strikes = state.setdefault("grade_failures", {})
    for sha, reason in private.get("grade_failures", {}).items():
        strikes.setdefault(sha, {})[private["round_id"]] = reason
        if len(strikes[sha]) >= GRADE_STRIKES:
            banned[sha] = f"failed grading in {len(strikes[sha])} rounds: {reason}"[:400]
    for sha, reason in banned.items():
        info = state["bodies"].get(sha, {})
        if sha in state["members"] or info.get("house"):
            continue  # a seated or house body is never condemned or deleted here
        if sha in state["bodies"] and sha not in new and sha not in strikes:
            continue  # nor an earlier-admitted body, except after repeated grading failures
        state["rejected"][sha] = reason
        state["bodies"].pop(sha, None)
        shutil.rmtree(state_dir / "bodies" / sha, ignore_errors=True)
    for sha, twin in private.get("twins", {}).items():
        if sha in state["members"] or state["bodies"].get(sha, {}).get("house"):
            continue
        state.setdefault("twins", {})[twin["key"]] = {
            "partner": twin["partner"],
            "reason": twin["reason"],
        }
        state["bodies"].pop(sha, None)
        shutil.rmtree(state_dir / "bodies" / sha, ignore_errors=True)
    index = private["round_index"]
    for sha in [*private["pool"], *new]:
        if sha in state["bodies"]:
            state["bodies"][sha]["pooled"] = max(state["bodies"][sha].get("pooled", 0), index)
    for sha, info in state["bodies"].items():
        # A body out of the pool for PRUNE_ROUNDS rounds is retired: its folder goes, its hash
        # (so a re-commit is not re-admitted) and its sketch (for copy checks) stay. A body not yet
        # graded (no solo score, e.g. a grading failure being retried) keeps its weights.
        if (
            info["house"]
            or sha in state["members"]
            or info.get("pruned")
            or info.get("solo") is None
        ):
            continue
        if index - info.get("pooled", index) >= PRUNE_ROUNDS:
            shutil.rmtree(state_dir / "bodies" / sha, ignore_errors=True)
            info["pruned"] = True
    # A kept copy of an admission soup goes once no body still on disk was admitted against it.
    needed = {
        admission_key(members(info, state["bodies"]))
        for info in state["bodies"].values()
        if not info.get("pruned")
        for members in (admission_soup, admission_week)
    }
    for copy in (state_dir / "admission").glob("*"):
        if copy.name not in needed:
            shutil.rmtree(copy, ignore_errors=True)
    soups = state.setdefault("soup_cache", {})
    soups.update(dict.fromkeys(private["soup_keys"], index))
    # Kept at least as long as a later round can still pool the items they were graded on.
    keep = max(SOUP_CACHE_ROUNDS, private.get("decision", {}).get("requested", 1))
    for key, last in list(soups.items()):
        if index - last >= keep:
            (state_dir / "cache" / f"{key}.jsonl").unlink(missing_ok=True)
            del soups[key]
    state["rounds"] = index
    state["soup"] = f"rounds/{private['round_id']}/soup"
    state["round_id"] = private["round_id"]
    _write_json(state_dir / "pool.json", state)
    _write_json(state_dir / "decision.json", public)
    for other in (state_dir / "rounds").iterdir():
        if other != round_dir:
            shutil.rmtree(other / "soup", ignore_errors=True)
    ledger.record(private["round_id"], private["subset_ids"])
    return private
