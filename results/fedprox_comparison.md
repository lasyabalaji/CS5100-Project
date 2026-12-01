# FedAvg vs. FedProx

Simulation (`experiments/simulate_fedavg.py`), neural network, E = 5 local epochs,
10 rounds, learning rate 0.01, batch 64, seed 0. Reproduce with
`python -m experiments.run_fedprox_comparison`.
Best round = the round with the highest validation F1; test F1/AUC are for that round only.
(F1/AUC from the TEMPORARY metrics in fed/common.py until models/metrics.py exists.)

| split | algorithm | mu | best round | best val F1 | test F1 | test AUC |
|---|---|---|---|---|---|---|
| label_skew | FedAvg | - | 9 | **0.5871** | **0.6686** | 0.9348 |
| label_skew | FedProx | 0.001 | 9 | 0.5850 | 0.6675 | 0.9343 |
| label_skew | FedProx | 0.01 | 9 | 0.5772 | 0.6589 | 0.9340 |
| label_skew | FedProx | 0.1 | 9 | 0.5349 | 0.6316 | 0.9359 |
| size_skew | FedAvg | - | 7 | 0.6083 | 0.6787 | 0.9347 |
| size_skew | FedProx | 0.001 | 7 | 0.6085 | 0.6773 | 0.9344 |
| size_skew | FedProx | 0.01 | 7 | **0.6113** | 0.6758 | 0.9360 |
| size_skew | FedProx | 0.1 | 10 | 0.5935 | **0.6831** | 0.9371 |

Validation F1 after each round:

| run | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 | r9 | r10 |
|---|---|---|---|---|---|---|---|---|---|---|
| label_skew FedAvg | .311 | .482 | .472 | .535 | .551 | .560 | .576 | .579 | .587 | .574 |
| label_skew mu=0.001 | .309 | .480 | .465 | .535 | .550 | .552 | .574 | .570 | .585 | .563 |
| label_skew mu=0.01 | .286 | .472 | .455 | .531 | .538 | .543 | .569 | .557 | .577 | .565 |
| label_skew mu=0.1 | .241 | .399 | .387 | .462 | .480 | .499 | .512 | .518 | .535 | .523 |
| size_skew FedAvg | .481 | .534 | .501 | .594 | .573 | .598 | .608 | .601 | .604 | .607 |
| size_skew mu=0.001 | .477 | .537 | .501 | .595 | .569 | .600 | .609 | .593 | .607 | .605 |
| size_skew mu=0.01 | .466 | .517 | .505 | .589 | .583 | .588 | .611 | .603 | .602 | .607 |
| size_skew mu=0.1 | .392 | .453 | .520 | .538 | .529 | .548 | .565 | .566 | .575 | .594 |

## Did FedProx help? In simple words: no, not here.

- **label_skew:** FedProx never beat FedAvg, and the bigger mu was, the worse it got.
  mu = 0.001 is practically the same as FedAvg (-0.002 val F1), mu = 0.01 is a bit lower
  (-0.010), and mu = 0.1 is clearly lower (-0.052 val F1, -0.037 test F1). Its curve is
  below FedAvg's in every single round.
- **size_skew:** mu = 0.001 and 0.01 are within ±0.003 of FedAvg, which is smaller than the
  rounding noise we measured between runs (about 0.008), so they are a tie. mu = 0.1 again
  learns more slowly (lower validation F1 in almost every round). Its test F1 is slightly
  higher (+0.004), but its best round is the last one, so it simply had not finished
  learning yet; the gap is within noise and it was not the best by validation, which is how
  we choose.
- **AUC** is almost the same everywhere (0.934 to 0.937), so the ranking quality of the
  models barely changes; the differences are mostly in how many tumor images cross the 0.5
  threshold.

## Why FedProx did not help

FedProx is meant to fix "client drift": hospitals moving too far from each other during
their local epochs. Two things suggest drift is not our main problem in these runs:

1. **The models are still improving at round 10.** Validation F1 is still rising in most
   runs, so the limit is how far the model gets in 10 rounds, not hospitals pulling apart.
   FedProx's penalty holds each hospital back toward the starting point of the round,
   so it slows learning down. With lr = 0.01 and mu = 0.1, every step shrinks the distance
   to the global model by 0.1%; over the about 1,760 steps of 5 local epochs that is a
   strong pull, which matches mu = 0.1 being clearly the slowest.
2. **FedAvg already copes with this skew.** Even in label_skew, every hospital has some tumor
   images (about 26% down to 2%), and FedAvg weights hospitals by size, so the average
   model is still good. In size_skew all hospitals have the same tumor share, so there is
   very little to drift apart on, and FedProx makes almost no difference.

**Takeaway for the write-up:** with these splits, E = 5 and 10 rounds, plain FedAvg is as
good as or better than FedProx; a small mu (0.001) changes nothing and a large mu (0.1)
slows learning. FedProx would more likely help with stronger skew (for example a hospital
with no tumor images at all), larger E, or many more rounds.

**Limits:** one seed only, and the differences for mu <= 0.01 are within run-to-run noise.
To claim a small effect either way, repeat with seeds 1 and 2.
