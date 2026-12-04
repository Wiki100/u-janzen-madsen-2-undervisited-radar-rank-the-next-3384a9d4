# Method

## The task

Rank the games in a snapshot that are most likely to pass 100,000 total
visits within the 30 days after the snapshot. Only games with fewer than
25,000 visits at the snapshot are eligible; the answer is at most 10 ids,
likeliest first, or the empty list. Scoring is DCG-style: a correct pick
at rank `i` earns `1/log2(i+1)`, divided by the same sum over
`max(#picks, #breakouts)`. An empty list scores 1 when nothing broke out
and 0 otherwise, so listing a game on a nothing week costs the whole test.

The hidden snapshots are **simulated** by make.fun, not real Roblox data.
Everything below is fitted to the simulation as revealed by the 12 public
practice snapshots (3 quiet, 3 normal, 3 viral, 3 nothing weeks) and the
rules' description of how the snapshots are made.

## What the practice data shows

- A breakout needs, at the median, **5x its current daily level sustained
  for 30 days**. No breakout would clear 100,000 visits by holding its
  last-3-day level flat. Exponential growth that persists is the whole
  game.
- The log-linear slope of the 14-day daily series predicts the realised
  30-day multiplier monotonically (median multiplier ≈ `exp(2 × slope)`:
  slope 0 → 0.96x, +0.1 → 1.22x, +0.2 → 1.48x, +0.3 → 1.98x), but the
  distribution is wide — most positive-slope games still fade.
- **Favorites share and session length are staying-power signals.** Within
  the slope band 0.05–0.25, the high-favorites third breaks out 13.1% of
  the time vs 3.8% for the low third; high-session 11.5% vs 4.4%.
- **Launches are a separate population.** Games 1–5 days old with a recent
  level of 800–1,500 visits/day break out 16.9% of the time (400–800:
  7.1%; under 150: 0%). Games 60+ days old never broke out in the
  practice set (0/457).
- **One-day spikes fade.** A game whose biggest day is 5–40x its median
  and then decays almost never breaks out, however fast its 14-day slope
  looks.
- **Week kind is visible in the platform drift.** Established games'
  daily totals, last 3 days vs first 3: viral 1.23–1.57, normal 1.02–1.13,
  quiet 0.98–1.10, nothing 0.85–0.88. The gap between 0.88 and 0.98 is
  what the empty-list gate uses.
- **Flat games sometimes break out anyway** (9 of 68 breakouts had slope
  ≈ 0, usually with high favorites/session). They are largely
  unpredictable; the model gives them a small quality-driven chance and
  never lets them crowd out visible growers.

## The two models

Both models use the same per-game features: recent level (mean of the
non-zero daily visits of the last 3 days), 14-day log-linear slope,
7-day slope, deceleration (slope14 − slope7), favorites share, session
length, age, spike ratio (max/median daily), number of non-zero days,
platform drift, and the visits still needed to reach 100,000.

**Model A — generative projection.** The future multiplier
`M = (average daily visits over the next 30 days) / recent level` is
modelled as `log M ~ Normal(mu, sigma)` with `mu` linear in the features
(OLS on all 2,325 eligible practice games, R² = 0.47, σ = 0.665). The
breakout probability is `P(30 × level × M ≥ 100,000 − visits)`.

Coefficients `[const, slope14, slope7, fav−0.05, (sess−13)/10,
log(age+1), log(spike), nz/14, drift−1, log(level+1)]`:
`[0.197, 7.521, −1.888, 2.098, 0.079, −0.125, −0.788, 0.791, 0.557,
−0.038]`, σ = 0.665. (The spike term is capped at `log(spike) ≤ 3`.)

**Model B — direct classifier.** A ridge-regularised logistic regression
(λ = 10) on the breakout indicator itself (68 positives), with the
features above plus launch/old indicators, flat×quality interactions and
the log-ratio of visits-needed to current level. Features are
standardised before the regression; the intercept is −5.173.

Feature order and standardisation (mean, sd), then coefficient:

| # | feature | mean | sd | β |
|---|---------|------|----|---|
| 1 | slope14 | 0.015 | 0.087 | 0.791 |
| 2 | decel (slope14 − slope7) | 0.001 | 0.108 | 0.204 |
| 3 | fav − 0.05 | 0.002 | 0.030 | 0.367 |
| 4 | (sess − 13)/10 | 0.090 | 0.775 | 0.281 |
| 5 | (fav − 0.05) × flat × 10 | 0.002 | 0.040 | 0.011 |
| 6 | ((sess − 13)/10) × flat × 10 | 0.080 | 1.022 | −0.052 |
| 7 | log(age + 1) | 3.652 | 1.481 | −0.177 |
| 8 | old (age > 55) | 0.382 | 0.486 | −0.329 |
| 9 | log(spike), capped at 3 | 0.633 | 0.745 | −0.518 |
| 10 | nz/14 | 0.852 | 0.288 | 0.328 |
| 11 | drift − 1 | 0.098 | 0.230 | 0.604 |
| 12 | launch (age ≤ 5) | 0.144 | 0.351 | 0.018 |
| 13 | launch × log(level + 1) | 0.840 | 2.088 | 0.121 |
| 14 | log(level + 1) | 4.750 | 1.560 | 0.749 |
| 15 | log(need / (30 × level)) | 3.326 | 1.634 | −0.691 |

where `flat = max(0, 0.12 − slope14)` and the logit is clamped to
[−30, 30] before the sigmoid.

**Ensemble.** The final probability is the mean of the two models.
Averaging hedges each model's misfit: on the practice snapshots the
ensemble's mean score is 0.611 (model A alone 0.574, model B alone
0.635 but the more overfit of the two); on 60 freshly simulated weeks it
is 0.765 (A 0.744, B 0.733).

## Decision rule

- Rank eligible games by the ensemble probability, highest first, ties
  broken by game id (deterministic output).
- List only games with probability ≥ 0.12, at most 10. A short list on a
  quiet week scores far better than a padded one: with 2 breakouts, 2
  correct picks score 1.0, while the same 2 hits buried in 10 picks score
  ≈ 0.40.
- If the platform drift is below 0.93 **and** the best game's probability
  is below 0.5, answer the empty list (nothing-broke-out week).

## Validation

Official checker (`node examples/reference/checker/pack/main.ts`) on the
13 public examples, run exactly as the grader runs it (one case per run,
`/input/<id>.in` → `/output/<id>.out`, 2 s cap):

| case | kind | score | bar | result |
|------|------|-------|-----|--------|
| ex1 | example | 1.000 | 1.0 | pass |
| p01 | quiet | 0.235 | 0.4 | fail |
| p02 | quiet | 0.442 | 0.4 | pass |
| p03 | quiet | 0.509 | 0.4 | pass |
| p04 | normal | 0.339 | 0.4 | fail |
| p05 | normal | 0.360 | 0.4 | fail |
| p06 | normal | 0.396 | 0.4 | fail |
| p07 | viral | 0.489 | 0.4 | pass |
| p08 | viral | 0.782 | 0.4 | pass |
| p09 | viral | 0.393 | 0.4 | fail |
| p10 | nothing | 1.000 | 0.4 | pass |
| p11 | nothing | 1.000 | 0.4 | pass |
| p12 | nothing | 1.000 | 0.4 | pass |

Total **60/100** dev points, mean score **0.611**. Naive baselines on the
same set: rank by last-day visits 4/100, by total visits 4/100, by slope
12/100, always-empty 24/100.

Out-of-sample check: a simulator re-implementing the rules' generative
process (week kinds, grower/fading/spike/launch/late-riser archetypes,
quality-driven growth horizons, platform drift), calibrated so its
breakout counts, drift ratios and eligibility share match the practice
snapshots. On 60 fresh simulated weeks (15 per kind) the program averages
0.765 and passes 56/60 at the 0.4 bar (quiet 0.553, normal 0.704, viral
0.888, nothing 1.000).

Runtime is ~0.05 s per case (cap 2 s). The program is deterministic: no
randomness, no clock, no network, pure Python standard library. Any
unexpected input (malformed JSON, missing fields, empty snapshot) still
produces a valid JSON answer instead of crashing the case.

## History

- **v1** — model A only, threshold 0.10: 60/100 dev points, mean 0.574.
- **v2** — ensemble of A and B, threshold 0.12: 60/100 dev points, mean
  0.611; simulated-week mean 0.765 (v1: 0.744). The ensemble is the
  submitted version.
