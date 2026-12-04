# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Wiki100/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Wiki100/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
`main.py` (Python 3.13, standard library only) reads a snapshot of Roblox
games from `/input/<id>.in` and writes the games it expects to pass
100,000 visits within the next 30 days, likeliest first, to
`/output/<id>.out`.

On the 13 public examples the official checker gives **60/100 points**:
the example plus 7 of the 12 practice snapshots pass, and all three
nothing-broke-out weeks score a perfect 1.0 with an empty list. The mean
score is 0.611 (naive baselines on the same set: 0.04–0.24). On 60 fresh
simulated weeks from a re-implementation of the rules' simulation, the
same program averages 0.765 and passes 56/60 at the 0.4 bar.

## How it works

The hidden snapshots are simulated, not real Roblox data, so the ranker
is built around the simulation described in the rules (METHOD.md has the
full write-up with fitted coefficients and validation):

- **Sustained growth is the whole game.** A breakout needs roughly 5x
  its current daily level held for 30 days, so flat-at-current-level
  games almost never break out — only growers with staying power do.
  The ranker estimates each game's recent level (mean of the non-zero
  daily visits of the last 3 days) and the log-linear growth slope of
  its 14-day series.
- **Staying power.** Favorites share and session length are the
  simulation's noisy signals of whether growth persists; within the same
  growth band, high-favorites games break out about 3x as often.
- **Spike discount.** A one-day spike that fades (high max/median daily
  visits) is penalised; those games look fast but almost never break out.
- **Launches.** Games 1–5 days old with a high recent level are a
  separate population: at a level of 800–1,500 visits/day they break out
  about 17% of the time.
- **Week kind.** The platform drift (established games' daily totals,
  last 3 days vs first 3) separates viral weeks (drift ≥ 1.2) from
  nothing weeks (drift ≤ 0.88). When drift is below 0.93 and no game
  looks likely, the answer is the empty list — the only answer that
  scores on a nothing-broke-out week.
- **Ensemble.** The final probability is the average of a generative
  projection model (log-multiplier regression) and a ridge-regularised
  logistic classifier, both fitted on the 12 public practice snapshots.
  Only games with probability ≥ 0.12 are listed, at most 10.

## Run it

```sh
# grader-style: one case, /input holds only <id>.in
python3 -P -s main.py            # reads /input/*.in, writes /output/<id>.out
# local test:
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

Deterministic (no randomness, no clock, no network), ~0.05 s per case
against the 2 s cap, pure standard library. Malformed or empty input
still produces a valid JSON answer instead of crashing the case.

## Files

- `main.py` — the entry program.
- `METHOD.md` — the full method, fitted coefficients, and validation.
- `LICENSE` — MIT.
- `.makefun/owner.json` — payout wallet.
