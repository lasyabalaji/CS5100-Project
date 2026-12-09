# Running the federated system (server + hospitals)

This is the handoff for building the Docker containers. There is **one server** and
**one container per hospital** (4 by default). They talk over plain TCP. The only
package needed is `numpy` (already in `requirements.txt`). Everything else is the
Python standard library. Tested with Python 3.13 and numpy 2.5.

All commands are run from the repo's main folder (the folder that contains `fed/`,
`models/` and `data/`), because they use `python -m fed.server` and `python -m fed.client`.

## 1. What each container needs

| Container | Code folders | Data files | Writes |
|---|---|---|---|
| server | `fed/`, `models/` | `data/hospitals/val.npz`, `data/hospitals/test.npz` | `results/server_<run_name>/` |
| hospital *k* | `fed/`, `models/` | **only** `data/hospitals/<mode>/hospital_<k>.npz` | nothing (prints to the console) |

- Copy the **whole** `fed/` and `models/` folders (including the `__init__.py` files).
  `experiments/` and the rest of `data/` are not needed.
- A hospital container must get **only its own file**, for example hospital 2 in the
  label_skew experiment gets only `data/hospitals/label_skew/hospital_2.npz`. It never
  needs `val.npz`, `test.npz`, or any other hospital's file. That is the privacy point of the
  project, so it is best not to copy the other files into the container at all.
- To run more than one split (iid, label_skew, size_skew) with the same container, mount
  that hospital's file for each mode, e.g. `data/hospitals/iid/hospital_2.npz` and
  `data/hospitals/label_skew/hospital_2.npz` (still only hospital 2's files).
- The server's results folder should be a mounted volume, so the results survive after the
  container stops.

File sizes (float32 images): one hospital file is about 210 MB in memory (hospital 0 in
size_skew is about 420 MB). `val.npz` + `test.npz` are about 160 MB. Plan for roughly
0.5 GB of RAM per hospital container and 0.5 GB for the server.

## 2. Ports

- The server listens on **TCP port 5000** (change it with `--port`).
- Hospitals connect **out** to the server. They don't listen on any port.
- In Docker: expose/publish port 5000 on the server container only, and put all containers
  on the same network. Hospitals use the server's container/service name as `--host`.

## 3. Start the server

```bash
python -m fed.server --host 0.0.0.0 --port 5000 --mode iid --model nn --E 1 --rounds 3 --n_hospitals 4
```

| Option | Default | Meaning |
|---|---|---|
| `--host` | `0.0.0.0` | address to listen on. `0.0.0.0` = every network interface (needed in Docker) |
| `--port` | `5000` | TCP port to listen on |
| `--mode` | `iid` | `iid`, `label_skew` or `size_skew`. Must match what the hospitals use (a hospital with a different mode stops with an error) |
| `--model` | `nn` | `lr` (logistic regression) or `nn` (neural network) |
| `--E` | `1` | local epochs each hospital trains per round |
| `--rounds` | `10` | number of rounds |
| `--n_hospitals` | `4` | how many hospitals to wait for. Their ids must be `0 .. n_hospitals-1` |
| `--seed` | `0` | random seed (starting weights and each hospital's shuffling) |
| `--algo` | `fedavg` | `fedavg` or `fedprox` |
| `--mu` | `0` | FedProx strength (only with `--algo fedprox`; e.g. 0.001, 0.01, 0.1) |
| `--timeout` | `600` | seconds to wait for each hospital's reply in a round. A hospital that is later is dropped and logged as missing |
| `--lr` | `0.01` | learning rate |
| `--batch_size` | `64` | mini-batch size |
| `--normalize` | `channel` | `channel` = standardize pixels per colour channel (recommended), `none` = raw pixels |
| `--connect_timeout` | `600` | seconds to wait for all hospitals to connect. After that it starts with whoever is there |
| `--min_hospitals` | `1` | refuse to start with fewer hospitals than this |
| `--data_dir` | `data/hospitals` | folder that holds `val.npz` and `test.npz` |
| `--results_dir` | `results` | where `server_<run_name>/` is written |
| `--run_name` | automatic | e.g. `fedavg_iid_nn_E1_R3_lr0.01_s0` |

All training settings are chosen **on the server only**. The server sends them to the
hospitals in its first message, so every hospital trains the same way.

## 4. Start each hospital

```bash
python -m fed.client --host <server address> --port 5000 --hospital_id 0 --mode iid
python -m fed.client --host <server address> --port 5000 --hospital_id 1 --mode iid
python -m fed.client --host <server address> --port 5000 --hospital_id 2 --mode iid
python -m fed.client --host <server address> --port 5000 --hospital_id 3 --mode iid
```

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | the server's address (in Docker: the server's service name, e.g. `server`) |
| `--port` | `5000` | the server's port |
| `--hospital_id` | (required) | 0, 1, 2 or 3. Decides which data file is loaded |
| `--mode` | `iid` | which split. The file loaded is `<data_dir>/<mode>/hospital_<id>.npz` |
| `--data_dir` | `data/hospitals` | folder that contains `<mode>/hospital_<id>.npz` |
| `--connect_wait` | `120` | keep retrying to reach the server for this many seconds |
| `--exit_after` | off | **testing only**: disconnect after this many rounds (a crash) |
| `--hang_after` | off | **testing only**: stop replying after this many rounds (a stuck hospital) |

**Start order does not matter.** Hospitals retry every 2 s for up to `--connect_wait`
seconds, and the server waits up to `--connect_timeout` seconds for all of them. So in
docker-compose no health check or `depends_on` wait is needed (`depends_on: [server]` is
still tidy).

## 5. What happens and when it ends

1. Each hospital connects and sends `HELLO` (its id, its number of images, and 7 summary
   numbers used to compute the colour mean/std; no images or labels).
2. The server runs the rounds. Each round it sends the global weights (about 1.2 MB for
   the NN, 9 KB for LR) to each hospital and gets the same amount back.
3. After the last round the server sends `DONE`. Hospitals then exit with code **0**. The
   server evaluates on the test set, saves the results and exits with code **0**.
4. A hospital that loses the server exits with code **1**.

Server output in `results/server_<run_name>/`:

| File | What is in it |
|---|---|
| `server_log.txt` | everything the server printed, with times |
| `rounds.csv` | one row per round: val F1/AUC, mean local loss, who replied, who was missing and why, bytes sent/received, seconds |
| `summary.json` | best round, best val F1, test F1/AUC, total bytes, rounds with missing hospitals |
| `config.json` | every setting, hospital sizes, the colour mean/std used |
| `best_weights.npz` | the best round's global weights |

## 6. Example docker-compose sketch

The real setup is `Dockerfile` and `docker-compose.yml` in the repo's main folder
(run with `docker compose up --build --abort-on-container-exit`). The sketch below is the
original handoff.

```yaml
services:
  server:
    command: python -m fed.server --host 0.0.0.0 --port 5000 --mode iid --model nn --E 1 --rounds 3 --n_hospitals 4
    ports: ["5000:5000"]
    volumes:
      - ./data/hospitals/val.npz:/app/data/hospitals/val.npz:ro
      - ./data/hospitals/test.npz:/app/data/hospitals/test.npz:ro
      - ./results:/app/results
  hospital0:
    command: python -m fed.client --host server --port 5000 --hospital_id 0 --mode iid
    volumes:
      - ./data/hospitals/iid/hospital_0.npz:/app/data/hospitals/iid/hospital_0.npz:ro
  # hospital1..hospital3: same, with their own id and their own file only
```

## 7. Running everything on one laptop without Docker

```bash
python -m experiments.run_local_federated --mode iid --model nn --E 1 --rounds 3
```

This starts the server and 4 hospitals as separate processes on `127.0.0.1:5000` and
tags each output line with `[server]`, `[h0]` ... `[h3]`.
