# Logistic regression with and without the tumor weight

Made by `python -m experiments.lr_tumor_weight`. Centralized (all 89,996 training images, 14.3% tumor), pixels standardized per colour channel, learning rate 0.001, batch 64. Test-set numbers, mean over seeds 0, 1, 2. The weighted model uses pos_weight = #not tumor / #tumor = 5.98, the same as every LR run in `results/final_results.md`.

## After all 50 epochs

| Model | Threshold | Test F1 | Test AUC | Images flagged tumor | Tumors found |
|---|---|---|---|---|---|
| unweighted | 0.500 | 0.005 | 0.817 | 1.2% | 0.3% |
| unweighted | 0.143 | 0.511 | 0.817 | 37.2% | 80.9% |
| weighted | 0.500 | 0.493 | 0.811 | 39.5% | 81.2% |

The middle row moves the unweighted model's cut-off from 0.5 to 1 / (1 + 5.98) = 0.143, the cut-off the weight is equivalent to for a fully converged model.

## Best epoch by validation F1 (how `results/final_results.md` picks)

| Model | Threshold | Test F1 | Test AUC | Images flagged tumor | Tumors found |
|---|---|---|---|---|---|
| unweighted | 0.500 | 0.338 | 0.771 | 18.4% | 37.3% |
| weighted | 0.500 | 0.458 | 0.792 | 49.4% | 88.8% |

Best epochs: unweighted 1, 1, 1; weighted 1, 1, 5.
