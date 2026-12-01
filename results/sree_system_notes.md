# System notes: federated server, hospitals, FedProx (Sree)

## 1. Architecture

One server and four hospitals, each a separate program (on one laptop as separate
processes, or in Docker as separate containers). They only talk over TCP, port 5000.

```
                         +---------------------------------+
                         |             SERVER              |
                         |  fed/server.py                  |
                         |  - global model                 |
                         |  - FedAvg (fed/aggregators.py)  |
                         |  - val.npz  (pick best round)   |
                         |  - test.npz (final score, once) |
                         +---------------------------------+
                           ^    |     ^    |     ^    |     ^    |
             UPDATE:       |    |     |    |     |    |     |    |   TRAIN:
             new weights + |    |     |    |     |    |     |    |   global weights +
             sample count  |    v     |    v     |    v     |    v   settings
                     +----------+ +----------+ +----------+ +----------+
                     | HOSPITAL | | HOSPITAL | | HOSPITAL | | HOSPITAL |
                     |    0     | |    1     | |    2     | |    3     |
                     | own .npz | | own .npz | | own .npz | | own .npz |
                     +----------+ +----------+ +----------+ +----------+
                       fed/client.py (one copy per hospital)
```

| File | Job |
|---|---|
| `fed/protocol.py` | the message format: HELLO, TRAIN, UPDATE, DONE (JSON header + weights as .npz bytes) |
| `fed/server.py` | waits for hospitals, runs the rounds, FedAvg, validation, timeouts, logs, final test |
| `fed/client.py` | one hospital: loads only its own file, trains when asked, sends back weights |
| `fed/aggregators.py` | FedAvg: weighted average of the hospitals' weights |
| `fed/fedprox.py` | FedProx local training (the extra pull toward the global weights) |
| `fed/common.py` | shared by the simulation and the real system: model choice, standardization, seeds, metrics |
| `experiments/simulate_fedavg.py` | the same algorithm on one machine without networking (fast experiments) |
| `experiments/run_local_federated.py` | starts the server and 4 hospitals as separate processes on one laptop |

## 2. How one round works

Before round 1, each hospital connects and sends **HELLO**: its id, its number of images,
and 7 summary numbers about its pixels (see section 3). The server waits until all
hospitals have connected.

Then, for each round r:

1. **Server -> every hospital: TRAIN.** The current global weights plus the settings
   (model, E, learning rate, batch size, algorithm, mu, shuffle seed, colour mean/std).
   Every hospital gets the same settings, so they all train the same way.
2. **Each hospital trains** E local epochs on its own images, starting from the global
   weights (mini-batch gradient descent, batch 64).
3. **Each hospital -> server: UPDATE.** Its new weights, its number of images, its last
   loss and how long it trained.
4. **Server: FedAvg.** `global = sum_k (n_k / n) * w_k`, over the hospitals that replied.
   A hospital with more images counts more.
5. **Server: validation.** F1 and AUC of the new global model on `val.npz`. If the F1 is
   the best so far, these weights are saved as the best round.

After the last round the server sends **DONE**, then scores the best round's weights
**once** on `test.npz` (F1 and AUC).

The hospitals train at the same time (in parallel), so a round takes about as long as the
slowest hospital, plus a moment for FedAvg and validation. For the NN with E = 1 on iid,
one round took about 4 s on the laptop.

## 3. How privacy is kept

- **Images and labels never leave a hospital.** A hospital program only ever sends HELLO
  and UPDATE messages, and neither contains X or y. It loads exactly one file, its own
  `hospital_<id>.npz` (a test checks this), and never reads val, test or other hospitals' files.
- **The server never sees training data.** It only has the shared validation and test sets.
- **Standardization without sharing pixels.** The models need the pixels standardized
  (subtract the mean, divide by the std of each colour channel), otherwise they predict
  "not tumor" for everything. The mean and std must come from the training data, which is
  split across the hospitals. So each hospital sends 7 numbers: for each of R, G, B the
  sum of its pixel values and the sum of their squares, plus how many pixels it summed.
  The server adds these up across hospitals:
  `mean = total sum / total count`, `std = sqrt(total sum of squares / total count - mean^2)`.
  This gives exactly the mean and std of all training pixels, without any pixel leaving a
  hospital. These 6 numbers are sent back to every hospital and also used for val and test,
  so all data is standardized the same way, and no val or test data is used to compute them.
- What a hospital does reveal: its number of images, 7 totals over tens of thousands of
  images, and its model weights. Weights can in principle leak a little about training
  data (that is a known limit of plain FedAvg, which methods like secure aggregation or
  differential privacy address). That is outside this project.
- Loading weights uses `allow_pickle=False`, so a bad or malicious message cannot run code
  on the receiver.

## 4. How timeouts and dropouts work

- Each round has a deadline: `--timeout` seconds (default 600) from when the server sends
  TRAIN. The server talks to every hospital at the same time (one thread per hospital), so
  one slow hospital does not hold up the others.
- **Hospital is too slow / stuck:** when the deadline passes, the server logs
  `MISSING hospital k: timeout`, closes that hospital's connection, and does FedAvg with
  whoever did reply (their weights are averaged by their own sample counts).
- **Hospital crashes / disconnects:** the server notices right away (the connection
  closes), logs `MISSING hospital k: disconnected`, and continues the same way.
- A dropped hospital is listed as missing in every later round too, until it reconnects.
  The server accepts reconnections between rounds, so a restarted hospital can join in
  again from the next round.
- If nobody replies in a round, the global model stays as it was. If no hospital is left,
  the server stops early and still scores the best round so far.
- Tested on the laptop (NN, iid, 3 rounds):
  - hospital 3 crashed after round 1: rounds 2 and 3 used hospitals 0, 1, 2; logged.
  - hospital 2 hung after round 1 with `--timeout 20`: round 2 waited exactly 20 s, then
    continued with 0, 1, 3; hospital 2 logged as missing in rounds 2 and 3.

## 5. What the logs show

`results/server_<run_name>/rounds.csv`, one row per round:

| Column | Meaning |
|---|---|
| `val_f1`, `val_auc` | the global model's score on the validation set after this round |
| `mean_local_loss` | average of the hospitals' last-epoch training loss |
| `n_replied`, `replied` | how many / which hospitals were averaged in this round |
| `missing` | which hospitals were missing and why (timeout, disconnected, not connected) |
| `bytes_sent`, `bytes_received` | real bytes on the network this round (about 4.96 MB each way for the NN with 4 hospitals, about 1.24 MB per hospital per direction) |
| `train_seconds`, `seconds` | time to get all replies / time for the whole round including validation |

Also `server_log.txt` (everything printed, with times), `summary.json` (best round, test
F1/AUC, total bytes, rounds with missing hospitals), `config.json` and `best_weights.npz`.

## 6. Does the real system give the same answer as the simulation?

Yes. NN, iid, E = 1, 3 rounds, seed 0:

| | val F1 (round 1 / 2 / 3) | test F1 | test AUC |
|---|---|---|---|
| network (server + 4 processes) | 0.2468 / 0.2914 / 0.3753 | 0.5439 | 0.9191 |
| simulation, 1 BLAS thread | 0.2468 / 0.2914 / 0.3753 | 0.5439 | 0.9191 |
| simulation, 4 BLAS threads (default) | 0.2417 / 0.2921 / 0.3833 | 0.5398 | 0.9190 |

With the same number of math-library threads the final weights are **bit-for-bit
identical**, so the networking adds no error at all. The small gap in the last row comes
from numpy's matrix multiply splitting the work across 4 threads instead of 1, which adds
the float32 numbers in a different order. That changes the last digit of some results,
and over about 1,000 gradient steps those tiny differences grow into a 0.004–0.008
difference in F1. It is rounding noise, not a bug, but it means F1 differences this small
between runs should not be read as real.

## 7. FedProx vs. FedAvg

- **FedAvg:** each hospital just minimizes its own loss for E epochs.
- **Problem:** when hospitals have very different data (label skew: 26% vs 2% tumor), and
  E is large, each hospital's model drifts toward its own data. Averaging models that
  drifted in different directions can give a worse global model ("client drift").
- **FedProx** adds a penalty to each hospital's loss that keeps it near the global weights
  it received this round:
  `local loss = data loss + (mu / 2) * ||w - w_global||^2`.
  Its gradient is `mu * (w - w_global)`, so every gradient step becomes
  `w <- w - lr * (data gradient + mu * (w - w_global))`.
  Bigger mu = stays closer to the global model. **mu = 0 is exactly FedAvg.**
- Nothing else changes: same messages, same FedAvg on the server. Only the hospital's
  training step differs. The server tells the hospitals `algo` and `mu`.
- **How it was implemented without changing Abdullah's model files:** the models' `train()`
  can't take an extra gradient term, so `fed/fedprox.py` repeats each model's training loop
  exactly (same shuffling, same batches) using the models' own gradient functions, and adds
  `mu * (w - w_global)` to each gradient. A test checks that with mu = 0 this gives the
  **bit-for-bit same weights** as the model's own `train()`. Another test checks a whole
  federated run with FedProx mu = 0 equals FedAvg. If the models' training code changes
  later, these tests will catch it.
- Results: see `results/fedprox_comparison.md`.
