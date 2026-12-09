# Final results

Made by `python -m experiments.make_results --budget 50`. Every number is the average over the seeds that were run; `n` is the number of seeds.

## Phase 2: validation F1 of federated training for each E (seed 0)

**Logistic regression**

| Split | E = 1 (50 rounds) | E = 5 (10 rounds) | E = 10 (5 rounds) | Best E |
|---|---|---|---|---|
| iid | 0.336 | 0.333 | 0.334 | 1 |
| label_skew | 0.335 | 0.332 | 0.327 | 1 |
| size_skew | 0.336 | 0.335 | 0.332 | 1 |

**Neural network**

| Split | E = 1 (50 rounds) | E = 5 (10 rounds) | E = 10 (5 rounds) | Best E |
|---|---|---|---|---|
| iid | 0.615 | 0.608 | 0.617 | 10 |
| label_skew | 0.589 | 0.583 | 0.570 | 1 |
| size_skew | 0.620 | 0.607 | 0.616 | 1 |

## Phase 3: test F1 (main comparison)

**Logistic regression** (centralized test F1 0.458, AUC 0.792, n = 3)

| Split | E used | Centralized | Federated | H0 | H1 | H2 | H3 | Avg hospital | Fed − avg | Hospitals helped | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iid | 1 | 0.458 | **0.458** | 0.470 | 0.449 | 0.452 | 0.460 | 0.458 | 0.000 | 2/4 | 3 |
| label_skew | 1 | 0.458 | **0.454** | 0.469 | 0.486 | 0.440 | 0.419 | 0.453 | 0.001 | 2/4 | 3 |
| size_skew | 1 | 0.458 | **0.458** | 0.452 | 0.445 | 0.447 | 0.445 | 0.447 | 0.011 | 4/4 | 3 |

**Neural network** (centralized test F1 0.693, AUC 0.931, n = 3)

| Split | E used | Centralized | Federated | H0 | H1 | H2 | H3 | Avg hospital | Fed − avg | Hospitals helped | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iid | 10 | 0.693 | **0.693** | 0.650 | 0.654 | 0.654 | 0.659 | 0.654 | 0.039 | 4/4 | 3 |
| label_skew | 1 | 0.693 | **0.671** | 0.668 | 0.676 | 0.604 | 0.206 | 0.539 | 0.132 | 3/4 | 3 |
| size_skew | 1 | 0.693 | **0.684** | 0.675 | 0.651 | 0.642 | 0.626 | 0.648 | 0.036 | 4/4 | 3 |

## Phase 3: test AUC

| Model | Split | Centralized | Federated | H0 | H1 | H2 | H3 |
|---|---|---|---|---|---|---|---|
| lr | iid | 0.792 | 0.802 | 0.799 | 0.775 | 0.795 | 0.795 |
| lr | label_skew | 0.792 | 0.794 | 0.799 | 0.813 | 0.783 | 0.745 |
| lr | size_skew | 0.792 | 0.797 | 0.760 | 0.780 | 0.795 | 0.787 |
| nn | iid | 0.931 | 0.938 | 0.920 | 0.922 | 0.923 | 0.918 |
| nn | label_skew | 0.931 | 0.935 | 0.926 | 0.929 | 0.912 | 0.880 |
| nn | size_skew | 0.931 | 0.934 | 0.927 | 0.916 | 0.917 | 0.908 |

## Model comparison (LR vs NN)

| Measure | LR | NN |
|---|---|---|
| Number of weights | 2353 | 309505 |
| Size of the weights sent per round | 9.2 KB | 1209.0 KB |
| Training time per epoch (centralized) | 0.3 s | 4.7 s |
| Centralized test F1 | 0.458 | 0.693 |
| Federated test F1, iid | 0.458 | 0.693 |
| Federated test F1, label_skew | 0.454 | 0.671 |
| Federated test F1, size_skew | 0.458 | 0.684 |

## Success criteria

- Logistic regression, iid: federated within 0.05 of centralized: **PASS** (0.458 vs 0.458)
- Logistic regression, label_skew: federated beats the average hospital by ≥ 0.02 on every seed: **FAIL** (gaps -0.012, -0.012, +0.026)
- Logistic regression, label_skew: federated within 0.05 of centralized: **PASS** (0.454 vs 0.458)
- Logistic regression, size_skew: federated beats the average hospital by ≥ 0.02 on every seed: **FAIL** (gaps +0.034, +0.002, -0.003)
- Logistic regression, size_skew: federated within 0.05 of centralized: **PASS** (0.458 vs 0.458)
- Neural network, iid: federated within 0.05 of centralized: **PASS** (0.693 vs 0.693)
- Neural network, label_skew: federated beats the average hospital by ≥ 0.02 on every seed: **PASS** (gaps +0.131, +0.134, +0.132)
- Neural network, label_skew: federated within 0.05 of centralized: **PASS** (0.671 vs 0.693)
- Neural network, size_skew: federated beats the average hospital by ≥ 0.02 on every seed: **PASS** (gaps +0.035, +0.040, +0.032)
- Neural network, size_skew: federated within 0.05 of centralized: **PASS** (0.684 vs 0.693)
