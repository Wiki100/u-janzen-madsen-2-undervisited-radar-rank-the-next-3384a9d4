#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

The hidden snapshots are simulated, not real Roblox data, so this ranker
is built around what the simulation rewards. A game breaks out when its
total visits reach 100,000 within 30 days of the snapshot, and only games
under 25,000 visits are eligible. Reaching the target from a low base
takes sustained exponential growth — roughly 5x the current daily level
held for a month — so the ranker looks for growers with staying power,
not for games that are merely big today.

For every eligible game we estimate a breakout probability as the average
of two models fitted on the 12 public practice snapshots:

  Model A — generative projection. The future multiplier M, defined as
  (average daily visits over the next 30 days) / (recent daily level),
  is modelled as log M ~ Normal(mu, sigma) with mu linear in the game
  features. The breakout probability is then
  P(30 * level * M >= 100,000 - visits), a normal tail probability.

  Model B — direct classifier. A ridge-regularised logistic regression
  (lambda = 10) on the breakout indicator itself, using the same
  features plus launch/old indicators, flat-game quality interactions,
  and the log ratio of visits still needed to the current level.

Averaging the two hedges each one's misfit: the projection alone is the
more principled model but misses flat-but-good games, while the
classifier alone fits the practice weeks best yet is the more overfit of
the two. The ensemble beats both on fresh simulated weeks.

Decision rule: rank eligible games by the ensemble probability, keep only
those with P >= 0.12, at most 10. If the whole platform is drifting down
(drift < 0.93) and no game looks likely (best P < 0.5), the week is
probably one where nothing broke out, so answer the empty list — the only
answer that scores on such a week.

I/O: read one JSON snapshot per <id>.in file from the input directory
(/input by default), write {"ranked": [...]} to <id>.out in the output
directory (/output by default). Pure standard library, deterministic
(no randomness, no clock, no network), ~0.05 s per case against the 2 s
cap. Any unexpected input (malformed JSON, missing fields, empty
snapshot) still yields a valid JSON answer instead of crashing the case.

Fitted on the 12 public practice snapshots; see METHOD.md for the full
write-up, coefficients and validation.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted parameters (v2). Both models were fitted on the 12 public practice
# snapshots; the numbers below are the fitted values, rounded as published
# in METHOD.md. Do not retune them by hand — behaviour is validated against
# the official checker at these exact values.
# ---------------------------------------------------------------------------

# Model A: log-multiplier OLS. Feature order:
#   [1, slope14, slope7, fav - 0.05, (sess - 13) / 10, log(age + 1),
#    min(log(spike), 3), nz / 14, drift - 1, log(level + 1)]
MODEL_A_BETA = [0.197, 7.521, -1.888, 2.098, 0.079, -0.125, -0.788, 0.791,
                0.557, -0.038]
MODEL_A_SIGMA = 0.665

# Model B: ridge logistic regression on standardised features. Feature order:
#   [slope14, decel, fav - 0.05, (sess - 13) / 10,
#    (fav - 0.05) * flat * 10, ((sess - 13) / 10) * flat * 10,
#    log(age + 1), old, min(log(spike), 3), nz / 14, drift - 1, launch,
#    launch * log(level + 1), log(level + 1),
#    log(max(need, 1) / (30 * max(level, 1)))]
# where flat = max(0, 0.12 - slope14), launch = 1 if age <= 5, old = 1 if
# age > 55. The intercept is MODEL_B_BETA[0]; the remaining 15 entries pair
# with MODEL_B_MEAN / MODEL_B_SD below.
MODEL_B_BETA = [-5.173, 0.791, 0.204, 0.367, 0.281, 0.011, -0.052, -0.177,
                -0.329, -0.518, 0.328, 0.604, 0.018, 0.121, 0.749, -0.691]
MODEL_B_MEAN = [0.015, 0.001, 0.002, 0.09, 0.002, 0.08, 3.652, 0.382, 0.633,
                0.852, 0.098, 0.144, 0.84, 4.75, 3.326]
MODEL_B_SD = [0.087, 0.108, 0.03, 0.775, 0.04, 1.022, 1.481, 0.486, 0.745,
              0.288, 0.23, 0.351, 2.088, 1.56, 1.634]

# Decision constants.
ELIGIBLE_VISITS = 25000   # games at or above this are not eligible
TARGET_VISITS = 100000    # breakout threshold
FORECAST_DAYS = 30        # horizon of the breakout window
MIN_PROB = 0.12           # minimum ensemble probability to list a game
MAX_PICKS = 10            # at most this many ids in the answer
GATE_DRIFT = 0.93         # drift below this + no likely game -> empty list
GATE_PROB = 0.5           # "likely" means best probability at least this


def _log_slope(series, indices):
    """OLS slope of log(daily visits) against day index, over the given
    day indices, using only days with positive visits. Returns 0.0 when
    fewer than three positive days (or a degenerate x-spread) are present,
    which also covers short or all-zero series."""
    xs, ys = [], []
    for i in indices:
        value = series[i]
        if value > 0:
            xs.append(i)
            ys.append(math.log(value))
    if len(xs) < 3:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if not spread:
        return 0.0
    return sum((x - mean_x) * (y - mean_y)
               for x, y in zip(xs, ys)) / spread


def _platform_drift(games):
    """Platform drift for the week: the ratio of the last-3-day to the
    first-3-day daily totals of the established games (visits >= 25,000).
    Viral weeks drift up, quiet weeks drift a little down, and
    nothing-broke-out weeks drift down hardest — the gap between 0.88 and
    0.98 is what the empty-list gate uses. Defaults to 1.0 (no drift)
    when no established game has a usable series."""
    established = []
    for game in games:
        daily = game.get("daily_visits") or []
        if (game.get("visits") or 0) >= ELIGIBLE_VISITS and len(daily) >= 3:
            established.append(
                [v for v in daily if isinstance(v, (int, float))])
    if not established:
        return 1.0
    width = min(len(d) for d in established)
    totals = [sum(d[i] for d in established) for i in range(width)]
    first = sum(totals[:3]) / 3.0
    last = sum(totals[-3:]) / 3.0
    return last / first if first > 0 else 1.0


def _extract_features(game, drift):
    """Per-game features shared by both models. Returns (level, features).

    level is the recent daily level: the mean of the non-zero daily visits
    of the last 3 days. Everything is read through .get() with defaults so
    one malformed record cannot sink a whole snapshot."""
    daily = game.get("daily_visits") or []
    daily = [v for v in daily if isinstance(v, (int, float))]
    visits = game.get("visits") or 0

    recent = [v for v in daily[-3:] if v > 0]
    level = sum(recent) / len(recent) if recent else 0.0

    positive = [v for v in daily if v > 0]
    if positive:
        ordered = sorted(positive)
        median = ordered[len(ordered) // 2]
    else:
        median = 0
    spike = (max(daily) / median) if median else 1.0

    days = len(daily)
    slope14 = _log_slope(daily, range(days))
    slope7 = _log_slope(daily, range(max(0, days - 7), days))

    return level, {
        "slope14": slope14,
        "slope7": slope7,
        "decel": slope14 - slope7,
        "fav": (game.get("favorites") or 0) / visits if visits else 0.0,
        "sess": game.get("avg_session_min") or 13.0,
        "age": game.get("days_since_release") or 30,
        "spike": spike,
        "nz": sum(1 for v in daily if v > 0),
        "drift": drift,
        "need": TARGET_VISITS - visits,
    }


def _model_a_prob(features, level):
    """Model A: generative projection. log M ~ Normal(mu, sigma) with mu
    linear in the features; the breakout probability is the normal tail
    P(30 * level * M >= need), i.e. P(log M >= log(need / (30 * level)))."""
    row = [
        1.0,
        features["slope14"],
        features["slope7"],
        features["fav"] - 0.05,
        (features["sess"] - 13.0) / 10.0,
        math.log(features["age"] + 1),
        min(math.log(features["spike"]), 3.0),
        features["nz"] / 14.0,
        features["drift"] - 1.0,
        math.log(level + 1),
    ]
    mu = sum(a * b for a, b in zip(row, MODEL_A_BETA))
    required = math.log(features["need"] / (FORECAST_DAYS * level))
    z = (mu - required) / MODEL_A_SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _model_b_prob(features, level):
    """Model B: ridge logistic regression on the breakout indicator. The
    flat-game quality interactions give flat-but-good games a small
    chance instead of none, and the launch indicator lets 1–5-day-old
    games with a high level score as their own population."""
    flat = max(0.0, 0.12 - features["slope14"])
    launch = 1.0 if features["age"] <= 5 else 0.0
    old = 1.0 if features["age"] > 55 else 0.0
    row = [
        features["slope14"],
        features["decel"],
        features["fav"] - 0.05,
        (features["sess"] - 13.0) / 10.0,
        (features["fav"] - 0.05) * flat * 10,
        ((features["sess"] - 13.0) / 10.0) * flat * 10,
        math.log(features["age"] + 1),
        old,
        min(math.log(features["spike"]), 3.0),
        features["nz"] / 14.0,
        features["drift"] - 1.0,
        launch,
        launch * math.log(level + 1),
        math.log(level + 1),
        math.log(max(features["need"], 1) /
                 (FORECAST_DAYS * max(level, 1))),
    ]
    standardised = [1.0] + [(v - m) / s
                            for v, m, s in zip(row, MODEL_B_MEAN, MODEL_B_SD)]
    z = sum(a * b for a, b in zip(standardised, MODEL_B_BETA))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _breakout_probability(game, drift):
    """Ensemble probability: the mean of the two models. A game with no
    recent visits at all (level 0) cannot grow to the target, so it
    scores exactly 0."""
    level, features = _extract_features(game, drift)
    if level <= 0:
        return 0.0
    return 0.5 * _model_a_prob(features, level) + \
        0.5 * _model_b_prob(features, level)


def rank(snapshot):
    """Rank a snapshot: eligible games (visits < 25,000) by ensemble
    breakout probability, highest first, with ties broken by game id so
    the output is deterministic. Only games at or above MIN_PROB are
    listed, at most MAX_PICKS. On a week where the platform drifts down
    and no game looks likely, the empty list is the answer."""
    games = snapshot["games"]
    drift = _platform_drift(games)
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_VISITS:
            continue
        scored.append((_breakout_probability(game, drift), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    if drift < GATE_DRIFT and scored[0][0] < GATE_PROB:
        return []
    return [game_id for prob, game_id in scored if prob >= MIN_PROB][:MAX_PICKS]


def _case_ids(input_dir):
    return sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(input_dir):
        # Local fallback: examples next to this file, or argv[1]; outputs
        # go to an out/ directory next to this file.
        here = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(here, "examples", "input")
        input_dir = sys.argv[1] if len(sys.argv) > 1 else candidate
        if not os.path.isdir(output_dir):
            output_dir = os.path.join(here, "out")
    os.makedirs(output_dir, exist_ok=True)
    for filename in _case_ids(input_dir):
        case_id = filename[:-3]
        try:
            with open(os.path.join(input_dir, filename),
                      "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            picks = rank(snapshot)
        except Exception:
            # Never crash a case: an empty list is always a valid answer.
            picks = []
        with open(os.path.join(output_dir, case_id + ".out"),
                  "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
