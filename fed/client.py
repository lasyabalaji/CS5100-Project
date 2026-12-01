"""
One hospital. Connects to the server (fed/server.py) and trains on its own data only.

It reads exactly ONE data file: <data_dir>/<mode>/hospital_<id>.npz. It never opens any
other hospital's file, val.npz or test.npz.

What leaves this hospital:
  HELLO  (once): hospital id, number of images, and 7 summary numbers (per-channel pixel
                 sums and sums of squares, and the pixel count) so the server can work out
                 one mean/std for standardizing. No images, pixels or labels.
  UPDATE (every round): the trained weights, the number of images, the last epoch's loss
                 and how long training took.
X and y are never sent.

All training settings (model, E, learning rate, batch size, algo, mu, seed, mean/std)
come from the server's TRAIN message, so every hospital trains the same way.

Run:  python -m fed.client --host 127.0.0.1 --port 5000 --hospital_id 0 --mode iid
"""
import argparse
import socket
import sys
import time

from fed import protocol as P
from fed.common import channel_summary, hospital_file, load_npz, local_train, make_model, standardize_


def log(k, msg):
    print(f"[{time.strftime('%H:%M:%S')}] hospital {k}: {msg}", flush=True)


def connect(host, port, wait_seconds, k):
    """Keep trying until the server is up (it may start after us, e.g. in Docker)."""
    deadline = time.time() + wait_seconds
    while True:
        try:
            return socket.create_connection((host, port), timeout=10)
        except OSError as e:
            if time.time() >= deadline:
                raise ConnectionError(f"could not reach server at {host}:{port}: {e}") from None
            log(k, f"server not reachable yet ({e.__class__.__name__}), retrying...")
            time.sleep(2)


def run(args):
    k = args.hospital_id
    path = hospital_file(args.data_dir, args.mode, k)
    X, y = load_npz(path)                      # this hospital's data, and nothing else
    n = len(y)
    log(k, f"loaded {path}: {n} images, tumor share {y.mean():.3f}")
    summary = channel_summary(X)               # 7 numbers, computed on the raw pixels

    sock = connect(args.host, args.port, args.connect_wait, k)
    sock.settimeout(None)                      # training rounds can take a long time
    P.send_message(sock, P.HELLO, {"hospital_id": k, "n_samples": n, **summary})
    log(k, f"connected to {args.host}:{args.port}")

    model, prepared = None, False
    rounds_done = 0
    try:
        while True:
            msg_type, cfg, weights = P.recv_message(sock, expect=(P.TRAIN, P.DONE))
            if msg_type == P.DONE:
                log(k, f"server says training is done after {cfg['rounds']} rounds")
                break

            r = cfg["round"]
            if args.hang_after is not None and rounds_done >= args.hang_after:
                # TEST ONLY: pretend to be stuck. Never reply; wait until the server gives up
                # on us and closes the connection.
                log(k, f"TEST: hanging in round {r} (will not reply)")
                while sock.recv(1 << 16):
                    pass
                log(k, "server closed the connection")
                return

            if not prepared:                   # first TRAIN: set up with the server's settings
                if cfg.get("mode") not in (None, args.mode):
                    raise SystemExit(f"server runs mode {cfg['mode']!r} but this hospital "
                                     f"loaded {args.mode!r}")
                if cfg.get("normalize") == "channel":
                    standardize_(X, cfg["channel_mean"], cfg["channel_std"])
                model = make_model(cfg["model"], X.shape[1], cfg.get("model_seed", 0))
                prepared = True
                log(k, f"settings from server: model={cfg['model']} algo={cfg.get('algo')} "
                       f"mu={cfg.get('mu')} E={cfg['epochs']} lr={cfg['lr']} "
                       f"batch={cfg['batch_size']} normalize={cfg.get('normalize')}")

            t0 = time.time()
            model.set_weights(weights)
            losses = local_train(model, X, y, cfg["epochs"], cfg["lr"], cfg["batch_size"],
                                 cfg["seed"], cfg.get("algo", "fedavg"), cfg.get("mu", 0.0),
                                 global_weights=weights)
            secs = time.time() - t0
            loss = float(losses[-1]) if losses else float("nan")
            P.send_message(sock, P.UPDATE, {"round": r, "hospital_id": k, "n_samples": n,
                                            "loss": loss, "train_seconds": secs},
                           model.get_weights())
            rounds_done += 1
            log(k, f"round {r}: trained {cfg['epochs']} epoch(s) in {secs:.1f}s, "
                   f"loss {loss:.4f}, sent weights")

            if args.exit_after is not None and rounds_done >= args.exit_after:
                log(k, f"TEST: exiting on purpose after {rounds_done} round(s)")
                return
    except (ConnectionError, OSError) as e:
        log(k, f"lost connection to the server: {e}")
        sys.exit(1)
    finally:
        sock.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Federated learning hospital client")
    p.add_argument("--host", default="127.0.0.1", help="server address")
    p.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    p.add_argument("--hospital_id", type=int, required=True)
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"])
    p.add_argument("--data_dir", default="data/hospitals",
                   help="folder that holds <mode>/hospital_<id>.npz")
    p.add_argument("--connect_wait", type=float, default=120,
                   help="keep retrying to reach the server for this many seconds")
    # for testing the server's timeout handling only
    p.add_argument("--exit_after", type=int, default=None,
                   help="TEST: disconnect after this many rounds (simulates a crash)")
    p.add_argument("--hang_after", type=int, default=None,
                   help="TEST: stop replying after this many rounds (simulates a stuck hospital)")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
