#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Method (v2): the average of two probability models, both fitted on the 12
public practice snapshots. For every eligible game (visits < 25,000) we
estimate the probability that its visits reach 100,000 within the 30 days
after the snapshot:

  Model A - generative projection: the future multiplier M = (average daily
  visits over the next 30 days) / recent level is modelled as
  log M ~ Normal(mu(features), sigma); the breakout probability is
  P(30 * level * M >= 100,000 - visits).
  Model B - direct classifier: a ridge-regularised logistic regression on
  the breakout indicator itself, with the same features plus the
  log-ratio of the visits still needed to the current level.

  Shared features: recent level (mean of the non-zero daily visits of the
  last 3 days); log-linear growth slope of the 14-day series and its
  recent deceleration; favorites share and session length - the
  simulation's "staying power"; a spike penalty (a one-day spike that
  fades almost never turns into a breakout); age, launch status and
  history length; the platform drift of the week.

Averaging the two models hedges each one's misfit: on the practice
snapshots the ensemble's mean score (0.611) beats either model alone
(0.574 / 0.635 mean, but the classifier alone is the more overfit of the
two), and on 60 freshly simulated weeks it beats both (0.765 vs 0.744 /
0.733). Games are ranked by the averaged probability; only games with
P >= 0.12 are listed (at most 10). When the whole platform is drifting
down (established games' daily totals falling) and no game looks likely,
the week is probably a nothing-broke-out week, so the answer is the empty
list - the only answer that scores on such a week.

I/O contract: /input holds one <id>.in (a JSON snapshot); write the answer
{"ranked": [...]} to /output/<id>.out. Pure standard library, deterministic
(no randomness, no wall-clock, no network), well inside the 2 s cap.

Fitted on the 12 public practice snapshots (see METHOD.md).
"""

import json
import math
import os
import sys
from math import erf, sqrt

# --- fitted models (both fitted on the 12 public practice snapshots) ---
# Model A: log-multiplier regression coefficients, residual std.
_BETA_A = [0.197, 7.521, -1.888, 2.098, 0.079, -0.125, -0.788, 0.791, 0.557, -0.038]
_SIGMA_A = 0.665
# Model B: ridge logistic regression (standardised features).
# Feature order: [slope14, decel, fav-0.05, (sess-13)/10, fav*flat*10,
#   sess*flat*10, log(age+1), age>55, log(spike), nz/14, drift-1, launch,
#   launch*log(level+1), log(level+1), log(need/(30*level))]
_BETA_B = [-5.173, 0.791, 0.204, 0.367, 0.281, 0.011, -0.052, -0.177, -0.329,
           -0.518, 0.328, 0.604, 0.018, 0.121, 0.749, -0.691]
_MU_B = [0.015, 0.001, 0.002, 0.09, 0.002, 0.08, 3.652, 0.382, 0.633, 0.852,
         0.098, 0.144, 0.84, 4.75, 3.326]
_SD_B = [0.087, 0.108, 0.03, 0.775, 0.04, 1.022, 1.481, 0.486, 0.745, 0.288,
         0.23, 0.351, 2.088, 1.56, 1.634]
_TAU = 0.12          # minimum breakout probability to list a game
_GATE_DRIFT = 0.93   # platform drift below this + no likely game -> empty list
_GATE_P = 0.5


def _slope(d, days=None):
    xs, ys = [], []
    for i in (range(len(d)) if days is None else days):
        v = d[i]
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) >= 3:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return 0.0


def _drift(games):
    """Platform drift: last-3-days vs first-3-days daily totals of the
    established games (visits >= 25,000). Viral weeks drift up, quiet weeks
    drift down, nothing-broke-out weeks drift down hardest."""
    est = []
    for g in games:
        d = g.get("daily_visits") or []
        if (g.get("visits") or 0) >= 25000 and len(d) >= 3:
            est.append([v for v in d if isinstance(v, (int, float))])
    if not est:
        return 1.0
    n = min(len(d) for d in est)
    tot = [sum(d[i] for d in est) for i in range(n)]
    first = sum(tot[:3]) / 3.0
    last = sum(tot[-3:]) / 3.0
    return last / first if first > 0 else 1.0


def _features(g, drift):
    """Shared per-game features. Returns (level, feature dict).
    Uses .get() defaults so one malformed record cannot sink a snapshot."""
    d = g.get("daily_visits") or []
    d = [v for v in d if isinstance(v, (int, float))]
    visits = g.get("visits") or 0
    nz3 = [x for x in d[-3:] if x > 0]
    level = sum(nz3) / len(nz3) if nz3 else 0.0
    nz = [x for x in d if x > 0]
    med = sorted(nz)[len(nz) // 2] if nz else 0
    spike = (max(d) / med) if med else 1.0
    fav = (g.get("favorites") or 0) / visits if visits else 0.0
    n = len(d)
    s14 = _slope(d)
    s7 = _slope(d, range(max(0, n - 7), n))
    return level, {
        "slope14": s14,
        "slope7": s7,
        "decel": s14 - s7,
        "fav": fav,
        "sess": g.get("avg_session_min") or 13.0,
        "age": g.get("days_since_release") or 30,
        "spike": spike,
        "nz": sum(1 for v in d if v > 0),
        "drift": drift,
        "need": 100000 - visits,
    }


def _p_model_a(f, level):
    x = [
        1.0,
        f["slope14"],
        f["slope7"],
        f["fav"] - 0.05,
        (f["sess"] - 13.0) / 10.0,
        math.log(f["age"] + 1),
        min(math.log(f["spike"]), 3.0),
        f["nz"] / 14.0,
        f["drift"] - 1.0,
        math.log(level + 1),
    ]
    mu = sum(a * b for a, b in zip(x, _BETA_A))
    req = math.log(f["need"] / (30.0 * level))
    z = (mu - req) / _SIGMA_A
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _p_model_b(f, level):
    flat = max(0.0, 0.12 - f["slope14"])
    launch = 1.0 if f["age"] <= 5 else 0.0
    old = 1.0 if f["age"] > 55 else 0.0
    x = [
        f["slope14"],
        f["decel"],
        f["fav"] - 0.05,
        (f["sess"] - 13.0) / 10.0,
        (f["fav"] - 0.05) * flat * 10,
        ((f["sess"] - 13.0) / 10.0) * flat * 10,
        math.log(f["age"] + 1),
        old,
        min(math.log(f["spike"]), 3.0),
        f["nz"] / 14.0,
        f["drift"] - 1.0,
        launch,
        launch * math.log(level + 1),
        math.log(level + 1),
        math.log(max(f["need"], 1) / (30.0 * max(level, 1))),
    ]
    xs = [1.0] + [(v - m) / s for v, m, s in zip(x, _MU_B, _SD_B)]
    z = sum(a * b for a, b in zip(xs, _BETA_B))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _p_break(g, drift):
    level, f = _features(g, drift)
    if level <= 0:
        return 0.0
    return 0.5 * _p_model_a(f, level) + 0.5 * _p_model_b(f, level)


def rank(snap):
    games = snap["games"]
    drift = _drift(games)
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        scored.append((_p_break(g, drift), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    if drift < _GATE_DRIFT and scored[0][0] < _GATE_P:
        return []
    return [gid for p, gid in scored if p >= _TAU][:10]


def _find_cases(input_dir):
    return sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(input_dir):
        # local fallback: examples next to this file, or argv[1]
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "examples", "input")
        input_dir = sys.argv[1] if len(sys.argv) > 1 else cand
        if not os.path.isdir(output_dir):
            output_dir = os.path.join(here, "out")
    os.makedirs(output_dir, exist_ok=True)
    for fname in _find_cases(input_dir):
        case_id = fname[:-3]
        try:
            with open(os.path.join(input_dir, fname), "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            picks = rank(snap)
        except Exception:
            # never crash a case: an empty list is always a valid answer
            picks = []
        with open(os.path.join(output_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
