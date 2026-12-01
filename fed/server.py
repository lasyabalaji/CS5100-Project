"""
The federated server. Hospitals (fed/client.py) connect to it over TCP.

What it does:
  1. Waits until --n_hospitals hospitals have connected and said HELLO.
     Each HELLO carries the hospital's id, its number of images and 7 summary numbers
     (per-channel pixel sums), never any images or labels.
  2. Combines the summaries into one per-channel mean/std (training data only) and uses
     it to standardize val.npz and test.npz. The same 6 numbers go to every hospital.
  3. For each round:
       send TRAIN (settings + global weights) to every connected hospital
       -> wait up to --timeout seconds for each UPDATE (new weights + sample count)
       -> FedAvg over whoever replied (a slow or crashed hospital is logged and dropped)
       -> validation F1 on val.npz, keep the best round
  4. Sends DONE, evaluates the best round once on test.npz (F1 and AUC), saves everything
     to results/server_<run_name>/.

Only these files are read: <data_dir>/val.npz and <data_dir>/test.npz.

Run:  python -m fed.server --mode iid --model nn --E 1 --rounds 3 --n_hospitals 4
"""
import argparse
import csv
import json
import os
import socket
import threading
import time

import numpy as np

from fed import protocol as P
from fed.aggregators import fedavg
from fed.common import (METRICS_SOURCE, combine_channel_summaries, evaluate, hospital_seed,
                        load_npz, make_model, metrics_warning, standardize_)

SUMMARY_FIELDS = ("channel_sum", "channel_sqsum", "channel_count")


class CountingSocket:
    """Wraps a socket and counts the bytes that go through it, for the logs.
    fed/protocol.py only ever calls sendall() and recv(), so it works unchanged."""

    def __init__(self, sock):
        self.sock = sock
        self.sent = 0
        self.received = 0

    def sendall(self, data):
        self.sock.sendall(data)
        self.sent += len(data)

    def recv(self, n):
        data = self.sock.recv(n)
        self.received += len(data)
        return data

    def settimeout(self, t):
        self.sock.settimeout(t)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Server:
    def __init__(self, args):
        self.args = args
        self.run_name = args.run_name or default_run_name(args)
        self.out = os.path.join(args.results_dir, f"server_{self.run_name}")
        os.makedirs(self.out, exist_ok=True)
        self.log_file = open(os.path.join(self.out, "server_log.txt"), "w", encoding="utf-8")
        self.hospitals = {}          # hospital_id -> {"sock", "n_samples", "summary", "addr"}
        self.dropped = {}            # hospital_id -> reason, for hospitals that left
        self.mean = self.std = None
        self.port = args.port            # the real port (differs if --port 0 lets the OS pick)
        self.ready = threading.Event()   # set once the server is listening (used by tests)

    # ----------------------------------------------------------------- logging
    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    # -------------------------------------------------------------- connecting
    def accept_one(self, listener):
        """Accept one connection and read its HELLO. Returns True if a hospital joined."""
        conn, addr = listener.accept()
        sock = CountingSocket(conn)
        sock.settimeout(30)
        try:
            _, hello, _ = P.recv_message(sock, expect=P.HELLO)
            k = int(hello["hospital_id"])
            if not 0 <= k < self.args.n_hospitals:
                raise P.ProtocolError(f"hospital_id {k} is not in 0..{self.args.n_hospitals - 1}")
            if k in self.hospitals:
                raise P.ProtocolError(f"hospital {k} is already connected")
            if self.args.normalize == "channel" and not all(f in hello for f in SUMMARY_FIELDS):
                raise P.ProtocolError("HELLO is missing the channel summary")
            if int(hello["n_samples"]) <= 0:
                raise P.ProtocolError("n_samples must be positive")
        except (P.ProtocolError, OSError, ValueError, KeyError) as e:
            self.log(f"rejected connection from {addr[0]}:{addr[1]}: {e}")
            sock.close()
            return False
        sock.settimeout(None)
        self.hospitals[k] = {"sock": sock, "n_samples": int(hello["n_samples"]),
                             "summary": {f: hello.get(f) for f in SUMMARY_FIELDS},
                             "addr": f"{addr[0]}:{addr[1]}"}
        self.dropped.pop(k, None)
        self.log(f"hospital {k} connected from {addr[0]}:{addr[1]} "
                 f"({hello['n_samples']} images)")
        return True

    def wait_for_hospitals(self, listener):
        a = self.args
        self.log(f"waiting for {a.n_hospitals} hospitals on {a.host}:{self.port} "
                 f"(up to {a.connect_timeout:g}s)")
        deadline = time.time() + a.connect_timeout
        listener.settimeout(1.0)
        while len(self.hospitals) < a.n_hospitals and time.time() < deadline:
            try:
                self.accept_one(listener)
            except socket.timeout:
                continue
        missing = [k for k in range(a.n_hospitals) if k not in self.hospitals]
        if missing:
            self.log(f"only {len(self.hospitals)} of {a.n_hospitals} hospitals connected; "
                     f"missing {missing}")
            for k in missing:
                self.dropped[k] = "never connected"
        if len(self.hospitals) < a.min_hospitals:
            raise RuntimeError(f"need at least {a.min_hospitals} hospitals to start")

    def accept_rejoins(self, listener):
        """Between rounds: let a hospital that dropped out (or was late) join again."""
        listener.settimeout(0.0)
        while True:
            try:
                self.accept_one(listener)
            except (BlockingIOError, socket.timeout):
                break
            except OSError as e:
                self.log(f"accept error: {e}")
                break

    def drop(self, k, reason):
        h = self.hospitals.pop(k, None)
        if h is not None:
            h["sock"].close()
        self.dropped[k] = reason

    # ------------------------------------------------------------------ round
    def train_fields(self, r, k):
        a = self.args
        return {"round": r, "epochs": a.E, "lr": a.lr, "batch_size": a.batch_size,
                "seed": hospital_seed(a.seed, r, k), "model": a.model, "model_seed": a.seed,
                "algo": a.algo, "mu": a.mu, "mode": a.mode, "normalize": a.normalize,
                "channel_mean": None if self.mean is None else [float(v) for v in self.mean],
                "channel_std": None if self.std is None else [float(v) for v in self.std]}

    def run_round(self, r, global_weights):
        """Send TRAIN to every hospital, collect UPDATEs until the deadline.
        Returns (updates {k: (weights, n_samples, loss)}, missing {k: reason}, sent, received)."""
        timeout = self.args.timeout
        deadline = time.time() + timeout
        ids = sorted(self.hospitals)
        shapes = [np.shape(w) for w in global_weights]
        updates, errors = {}, {}
        before = {k: (self.hospitals[k]["sock"].sent, self.hospitals[k]["sock"].received)
                  for k in ids}

        def work(k):
            sock = self.hospitals[k]["sock"]
            try:
                sock.settimeout(max(deadline - time.time(), 0.001))
                P.send_message(sock, P.TRAIN, self.train_fields(r, k), global_weights)
                sock.settimeout(max(deadline - time.time(), 0.001))
                _, upd, w = P.recv_message(sock, expect=P.UPDATE)
                if upd["round"] != r or int(upd["hospital_id"]) != k:
                    raise P.ProtocolError(f"UPDATE for round {upd['round']} / hospital "
                                          f"{upd['hospital_id']}, expected round {r} / hospital {k}")
                if w is None or [np.shape(x) for x in w] != shapes:
                    raise P.ProtocolError("weights have the wrong shapes")
                if not all(np.all(np.isfinite(x)) for x in w):
                    raise P.ProtocolError("weights contain NaN or inf")
                updates[k] = (w, int(upd["n_samples"]), float(upd["loss"]))
            except socket.timeout:
                errors[k] = f"timeout (no reply within {timeout:g}s)"
            except (ConnectionError, OSError) as e:
                errors[k] = f"disconnected ({e.__class__.__name__})"
            except P.ProtocolError as e:
                errors[k] = f"bad message ({e})"

        threads = {k: threading.Thread(target=work, args=(k,), daemon=True) for k in ids}
        for t in threads.values():
            t.start()
        for k, t in threads.items():
            t.join(max(deadline - time.time(), 0) + 5)   # sockets time out by themselves
            if t.is_alive():
                errors.setdefault(k, f"timeout (no reply within {timeout:g}s)")
        updates = {k: v for k, v in list(updates.items()) if k not in errors}  # ignore late writes

        sent = sum(self.hospitals[k]["sock"].sent - before[k][0] for k in ids)
        received = sum(self.hospitals[k]["sock"].received - before[k][1] for k in ids)

        missing = {}
        for k in range(self.args.n_hospitals):
            if k in updates:
                continue
            if k in errors:
                missing[k] = errors[k]
                self.drop(k, f"{errors[k]} in round {r}")
            elif k in self.dropped:
                missing[k] = f"not connected: {self.dropped[k]}"
        return updates, missing, sent, received

    # ------------------------------------------------------------------- main
    def run(self):
        try:
            self._run()
        finally:
            self.log_file.close()

    def _run(self):
        a = self.args
        self.log(metrics_warning())
        self.log(f"run {self.run_name}: algo={a.algo} mu={a.mu} mode={a.mode} model={a.model} "
                 f"E={a.E} rounds={a.rounds} lr={a.lr} batch={a.batch_size} seed={a.seed} "
                 f"timeout={a.timeout:g}s normalize={a.normalize}")

        X_val, y_val = load_npz(os.path.join(a.data_dir, "val.npz"))
        X_test, y_test = load_npz(os.path.join(a.data_dir, "test.npz"))
        n_features = X_val.shape[1]

        listener = socket.create_server((a.host, a.port))
        self.port = listener.getsockname()[1]
        self.ready.set()
        history = []
        try:
            self.wait_for_hospitals(listener)
            sizes = {k: h["n_samples"] for k, h in sorted(self.hospitals.items())}
            self.log(f"hospital sizes: {sizes}")

            if a.normalize == "channel":
                self.mean, self.std = combine_channel_summaries(
                    [self.hospitals[k]["summary"] for k in sorted(self.hospitals)])
                standardize_(X_val, self.mean, self.std)
                standardize_(X_test, self.mean, self.std)
                self.log(f"channel mean {np.round(self.mean, 4).tolist()} "
                         f"std {np.round(self.std, 4).tolist()} "
                         f"(from hospitals {sorted(self.hospitals)}' pixel sums only)")

            np.random.seed(a.seed)
            model = make_model(a.model, n_features, a.seed)
            n_weights = sum(int(np.size(w)) for w in model.get_weights())
            self.log(f"model has {n_weights} weights "
                     f"({P.weights_nbytes(model.get_weights())} bytes per copy)")

            best = {"round": 0, "val_f1": -1.0, "weights": model.get_weights()}
            for r in range(1, a.rounds + 1):
                self.accept_rejoins(listener)
                if not self.hospitals:
                    self.log(f"round {r}: no hospitals left, stopping early")
                    break
                t0 = time.time()
                global_weights = model.get_weights()
                updates, missing, sent, received = self.run_round(r, global_weights)
                train_secs = time.time() - t0

                replied = sorted(updates)
                if replied:
                    model.set_weights(fedavg([updates[k][0] for k in replied],
                                             [updates[k][1] for k in replied]))
                else:
                    self.log(f"round {r}: nobody replied, global model unchanged")
                val_f1, val_auc = evaluate(model, X_val, y_val)
                secs = time.time() - t0
                losses = [updates[k][2] for k in replied]

                row = {"round": r, "val_f1": val_f1, "val_auc": val_auc,
                       "mean_local_loss": float(np.mean(losses)) if losses else float("nan"),
                       "n_replied": len(replied), "replied": " ".join(map(str, replied)),
                       "missing": "; ".join(f"{k}: {why}" for k, why in sorted(missing.items())),
                       "bytes_sent": sent, "bytes_received": received,
                       "train_seconds": train_secs, "seconds": secs}
                history.append(row)
                mark = ""
                if replied and val_f1 > best["val_f1"]:
                    best = {"round": r, "val_f1": val_f1, "weights": model.get_weights()}
                    mark = "  <- best so far"
                self.log(f"round {r:3d}  local loss {row['mean_local_loss']:.4f}  "
                         f"val F1 {val_f1:.4f}  val AUC {val_auc:.4f}  "
                         f"replied {replied}  sent {sent / 1e6:.2f} MB  "
                         f"received {received / 1e6:.2f} MB  ({secs:.1f}s){mark}")
                for k, why in sorted(missing.items()):
                    self.log(f"round {r:3d}  MISSING hospital {k}: {why}")
        finally:
            self.finish_hospitals(len(history))
            listener.close()

        if not history or best["round"] == 0:
            self.log("no round finished, nothing to evaluate")
            return
        model.set_weights(best["weights"])
        test_f1, test_auc = evaluate(model, X_test, y_test)
        self.log(f"best round {best['round']} (val F1 {best['val_f1']:.4f})")
        self.log(f"TEST  F1 {test_f1:.4f}  AUC {test_auc:.4f}")
        self.save(history, best, test_f1, test_auc, sizes)

    def finish_hospitals(self, rounds_done):
        for k in sorted(self.hospitals):
            try:
                self.hospitals[k]["sock"].settimeout(10)
                P.send_message(self.hospitals[k]["sock"], P.DONE, {"rounds": rounds_done})
            except OSError:
                pass
            self.hospitals[k]["sock"].close()

    def save(self, history, best, test_f1, test_auc, sizes):
        config = dict(vars(self.args))
        config.update({"run_name": self.run_name, "metrics": METRICS_SOURCE,
                       "hospital_sizes": sizes,
                       "channel_mean": None if self.mean is None else self.mean.tolist(),
                       "channel_std": None if self.std is None else self.std.tolist()})
        with open(os.path.join(self.out, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(self.out, "rounds.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        summary = {"best_round": best["round"], "best_val_f1": best["val_f1"],
                   "test_f1": test_f1, "test_auc": test_auc,
                   "rounds_run": len(history),
                   "total_bytes_sent": int(sum(h["bytes_sent"] for h in history)),
                   "total_bytes_received": int(sum(h["bytes_received"] for h in history)),
                   "rounds_with_missing_hospitals": [h["round"] for h in history if h["missing"]]}
        with open(os.path.join(self.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        np.savez(os.path.join(self.out, "best_weights.npz"), *best["weights"])
        self.log(f"saved results to {self.out}/")


def default_run_name(args):
    algo = "fedavg" if args.algo == "fedavg" else f"fedprox_mu{args.mu:g}"
    return f"{algo}_{args.mode}_{args.model}_E{args.E}_R{args.rounds}_lr{args.lr}_s{args.seed}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Federated learning server (FedAvg / FedProx)")
    p.add_argument("--host", default="0.0.0.0", help="address to listen on (0.0.0.0 = all)")
    p.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"],
                   help="which split the hospitals use (sent to them, used in the run name)")
    p.add_argument("--model", default="nn", choices=["lr", "nn"])
    p.add_argument("--E", type=int, default=1, help="local epochs per round")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--n_hospitals", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--algo", default="fedavg", choices=["fedavg", "fedprox"])
    p.add_argument("--mu", type=float, default=0.0, help="FedProx penalty strength")
    p.add_argument("--timeout", type=float, default=600,
                   help="seconds to wait for each hospital's reply in a round")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--normalize", default="channel", choices=["channel", "none"])
    p.add_argument("--connect_timeout", type=float, default=600,
                   help="seconds to wait for all hospitals to connect before starting")
    p.add_argument("--min_hospitals", type=int, default=1,
                   help="start anyway after --connect_timeout if at least this many joined")
    p.add_argument("--data_dir", default="data/hospitals", help="folder with val.npz and test.npz")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--run_name", default=None)
    a = p.parse_args(argv)
    if a.E < 1 or a.rounds < 1 or a.n_hospitals < 1:
        p.error("--E, --rounds and --n_hospitals must be at least 1")
    if a.mu < 0:
        p.error("--mu must be >= 0")
    if a.algo == "fedavg" and a.mu != 0:
        p.error("--mu only applies to --algo fedprox")
    if a.timeout <= 0:
        p.error("--timeout must be positive")
    return a


if __name__ == "__main__":
    Server(parse_args()).run()
