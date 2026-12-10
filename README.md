# Federated Learning for Tumor Detection

CS 5100 Final Project · Abdullah Ismail, Nour Shoreibah, Sree Lasya Balaji

## Overview

Hospitals want to train machine learning models together, but they cannot share patient
images because of privacy rules. Federated learning solves this: each hospital trains a
model on its own data and sends only the model weights to a central server, which
combines them into one global model. Patient data never leaves the hospital.

We simulate this with 4 mock hospitals. The task is to predict whether a colon tissue
image is **tumor** or **not tumor**. All models are written from scratch in NumPy.

## Dataset

We use **PathMNIST** from [MedMNIST](https://medmnist.com/): 28×28 color images of colon
tissue in 9 classes.

- About 90,000 training, 10,000 validation, and 7,200 test images
- Class 8 (colorectal adenocarcinoma epithelium) is labeled **tumor (1)**; all other
  classes are **not tumor (0)**
- About 14% of training images are tumor

The dataset is not stored in this repo. It downloads automatically the first time you
run the data loading script.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

## How to run

Run all commands from the repo's main folder.

**1. Load the data** (downloads PathMNIST on the first run)
```bash
python -m data.load_data
```

**2. Explore the data** (saves charts to `results/`)
```bash
python -m data.explore
```

**3. Make the mock hospitals**
```bash
python -m data.partition --mode iid --n 4
python -m data.partition --mode label_skew --n 4
python -m data.partition --mode size_skew --n 4
```

| Mode | What it does |
|---|---|
| `iid` | Random, equal split. Every hospital has about 14% tumor. |
| `label_skew` | Equal sizes, different tumor shares (about 26%, 18%, 10%, 2%). |
| `size_skew` | Same tumor share, but one hospital holds half the data. |

Each hospital's data is saved to its own file in `data/hospitals/<mode>/`. Two shared sets
that no hospital trains on are saved next to them: `data/hospitals/val.npz`, used to pick
the best epoch or round, and `data/hospitals/test.npz`, used once at the very end. The
split uses a fixed random seed, so everyone gets identical hospitals.

**4. Train one model on its own** (no federation, for the baselines)
```bash
python -m experiments.train_baseline --model lr --setting centralized
python -m experiments.train_baseline --model nn --setting hospital --mode label_skew --hospital 0
```

| Setting | What it trains on |
|---|---|
| `centralized` | Every hospital's data pooled back together. The best case. |
| `hospital` | One hospital's data only, chosen with `--hospital`. The worst case. |

`--lr` defaults to 0.001 for `lr` and 0.01 for `nn`. Only ~14% of images are tumor, so
logistic regression counts a tumor image `#not tumor / #tumor` times more in its loss,
exactly like each hospital does in federated runs. The neural network is unweighted.

**5. Federated training** (FedAvg or FedProx, all 4 hospitals, simulated on one machine)
```bash
python -m experiments.simulate_fedavg --mode iid --model lr --E 1 --rounds 50
python -m experiments.simulate_fedavg --mode label_skew --model nn --E 5 --rounds 10 --algo fedprox --mu 0.01
```

`--E` is how many epochs each hospital trains before sending its weights back.
`--normalize channel`, the default, standardizes the pixels per colour channel using six
fixed numbers; without it both models predict "not tumor" for every image. `--model nn`
uses `models/neural_net.py`, `--model lr` uses `models/logistic_regression.py`. Like
step 4, each hospital weights its own tumor images by `#not tumor / #tumor` for logistic
regression, and step 4 standardizes the pixels the same way. `--algo fedprox --mu <mu>`
adds the FedProx penalty from `fed/fedprox.py`. Early numbers are in
`results/old/preliminary_results.md`.

AI Disclosure: AI suggested an edit to the prose above

**6. Run the full experiments**
```bash
python -m experiments.run_phase3 --seeds 0 1 2
python -m experiments.make_results
python -m experiments.run_fedprox_comparison
```

`run_phase3` trains, for each seed and model, the centralized baseline and, for each
split, FedAvg plus each hospital alone. Finished runs are skipped, so it can be stopped
and restarted. Add `--E 5` and `--E 10` runs for the table that compares local epochs. `make_results` turns those runs into `results/final_results.md` and the
`results/fig_*.png` charts. `run_fedprox_comparison` compares FedAvg with FedProx
(mu = 0.001, 0.01, 0.1) on the skewed splits and writes
`results/fedprox_comparison_table.md`.

**7. Federated training simulated with Docker** (1 server + 4 hospitals, each in its own Docker container)
```bash
docker compose up --build --abort-on-container-exit
MODE=label_skew MODEL=lr LR=0.001 E=5 ROUNDS=10 docker compose up --abort-on-container-exit
```

Each hospital container gets only its own data file, and the server gets only `val.npz`
and `test.npz`. Settings are environment variables (`MODE`, `MODEL`, `E`, `ROUNDS`, `LR`,
`SEED`, `ALGO`, `MU`, `THREADS`); run step 3 for that `MODE` first. `THREADS` (default 3)
is the number of math-library threads per hospital; keep `4 × THREADS` at or below your CPU
count, or the hospitals fight over cores and each round gets about 30 times slower. Results go to
`results/server_<run_name>/`. To run the same server and hospitals as separate processes
without Docker, use `python -m experiments.run_local_federated --mode iid --model nn`.
Details are in `fed/RUNNING.md`.

**8. Run the tests**
```bash
python -m pytest
```

Every run in steps 4 to 7 writes its metrics and best weights to its own folder under
`results/`.

## Results

- `results/final_results.md`: federated vs. single hospital vs. centralized, for both models
- `results/fedprox_comparison.md`: FedAvg vs. FedProx on the skewed splits
- `results/data_summary.md`: dataset size, class balance, and pixel statistics
- `results/old/`: preliminary runs, superseded runs and smoke tests

## Code organization

```
data/
  load_data.py      loads PathMNIST and creates tumor / not tumor labels
  explore.py        class balance and sample image charts
  partition.py      splits training data into mock hospitals
  hospital_data.py  reads the hospital files back off disk
models/
  logistic_regression.py  logistic regression, with an optional weight on tumor images
  neural_net.py           two hidden layers, ReLU, written out by hand
  metrics.py              F1 and AUC
fed/
  aggregators.py    FedAvg: averages hospital weights, bigger hospitals count more
  fedprox.py        FedProx local training
  common.py         model, training and scoring helpers shared by the simulation and the real system
  protocol.py       messages between server and hospitals over TCP
  server.py         the federated server
  client.py         one hospital
  RUNNING.md        how to run the server and hospitals
experiments/
  train_baseline.py          one model on its own: centralized or a single hospital
  simulate_fedavg.py         the federated loop, simulated on one machine
  run_local_federated.py     the real server and hospitals as separate processes on one machine
  run_phase3.py              every run for the main comparison
  make_results.py            tables and charts from the Phase 3 runs
  run_fedprox_comparison.py  FedAvg vs. FedProx
docs/               design documents and system notes
results/            charts, metrics, and saved weights from every run
Dockerfile          one image for the server and every hospital
docker-compose.yml  1 server + 4 hospital containers
requirements.txt    Python packages
```

Tests sit next to the code they test (`test_*.py`).

## Project status

- [x] Dataset chosen, loaded, and explored
- [x] Mock hospitals (iid, label skew, size skew)
- [x] NumPy models: logistic regression and neural network
- [x] Federated server and hospital clients (Docker)
- [x] Experiments: federated vs. single hospital vs. centralized
- [x] FedAvg vs. FedProx
