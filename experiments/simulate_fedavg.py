"""
Federated training with FedAvg or FedProx, simulated on one machine (no networking).

Each round:
  1. the server sends the current global weights to all 4 hospitals
  2. each hospital trains E local epochs on its own data only
     (FedProx: with an extra pull toward the global weights, see fed/fedprox.py)
  3. each hospital sends back its new weights and its number of images
  4. the server combines them with FedAvg (bigger hospitals count more)
  5. the server checks validation F1 of the new global model; the best round is kept
At the end, the best round's weights are evaluated once on the test set (F1 and AUC).

The real networked version (fed/server.py + fed/client.py) uses the same helpers from
fed/common.py, so with the same settings and seed both should give the same numbers.

Run:  python -m experiments.simulate_fedavg --mode iid --model nn --E 1 --rounds 3
      python -m experiments.simulate_fedavg --mode label_skew --model nn --E 5 --rounds 10 --algo fedprox --mu 0.01
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from fed.aggregators import fedavg
from fed.common import (METRICS_SOURCE, channel_summary, combine_channel_summaries, evaluate,
                        hospital_file, hospital_seed, load_npz, local_train, make_model,
                        metrics_warning, standardize_)

HOSPITAL_DIR = "data/hospitals"
N_HOSPITALS = 4


def load_hospitals(mode, data_dir=HOSPITAL_DIR, n_hospitals=N_HOSPITALS):
    return [load_npz(hospital_file(data_dir, mode, i)) for i in range(n_hospitals)]


def federated_training(hospitals, X_val, y_val, model_name, E, rounds, lr, batch_size, seed,
                       algo="fedavg", mu=0.0, log=print):
    """The federated loop on already-prepared (standardized) data.

    hospitals: list of (X, y), one per hospital, in hospital-id order.
    Returns (history, best) where best = {"round", "val_f1", "weights"}.
    """
    sizes = [len(y) for _, y in hospitals]
    n_features = hospitals[0][0].shape[1]

    np.random.seed(seed)
    global_model = make_model(model_name, n_features, seed)   # the server's model
    local_model = make_model(model_name, n_features, seed)    # reused by each hospital in turn

    history = []
    best = {"round": 0, "val_f1": -1.0, "weights": global_model.get_weights()}

    for r in range(1, rounds + 1):
        t0 = time.time()
        global_weights = global_model.get_weights()
        new_weights, local_losses = [], []

        for k, (X_k, y_k) in enumerate(hospitals):
            local_model.set_weights(global_weights)                       # 1. server -> hospital
            losses = local_train(local_model, X_k, y_k, E, lr, batch_size,  # 2. local training
                                 hospital_seed(seed, r, k), algo, mu, global_weights)
            new_weights.append(local_model.get_weights())                 # 3. hospital -> server
            local_losses.append(float(losses[-1]) if losses else float("nan"))

        global_model.set_weights(fedavg(new_weights, sizes))              # 4. FedAvg

        val_f1, val_auc = evaluate(global_model, X_val, y_val)            # 5. validation
        secs = time.time() - t0
        history.append({"round": r, "val_f1": val_f1, "val_auc": val_auc,
                        "mean_local_loss": float(np.mean(local_losses)), "seconds": secs})
        mark = ""
        if val_f1 > best["val_f1"]:
            best = {"round": r, "val_f1": val_f1, "weights": global_model.get_weights()}
            mark = "  <- best so far"
        log(f"round {r:3d}  local loss {np.mean(local_losses):.4f}  "
            f"val F1 {val_f1:.4f}  val AUC {val_auc:.4f}  ({secs:.1f}s){mark}")
    return history, best


def run(args):
    print(metrics_warning())
    hospitals = load_hospitals(args.mode)
    X_val, y_val = load_npz(os.path.join(HOSPITAL_DIR, "val.npz"))
    X_test, y_test = load_npz(os.path.join(HOSPITAL_DIR, "test.npz"))

    mean = std = None
    if args.normalize == "channel":
        # same as the real system: hospitals share only per-channel sums, never pixels
        mean, std = combine_channel_summaries([channel_summary(X) for X, _ in hospitals])
        for X, _ in hospitals:
            standardize_(X, mean, std)
        standardize_(X_val, mean, std)
        standardize_(X_test, mean, std)
    sizes = [len(y) for _, y in hospitals]

    print(f"algo={args.algo} mu={args.mu} mode={args.mode} model={args.model} E={args.E} "
          f"rounds={args.rounds} lr={args.lr} batch={args.batch_size} seed={args.seed} "
          f"normalize={args.normalize}")
    print(f"hospital sizes: {sizes}")
    if mean is not None:
        print(f"channel mean {np.round(mean, 4).tolist()}  std {np.round(std, 4).tolist()}")

    history, best = federated_training(hospitals, X_val, y_val, args.model, args.E, args.rounds,
                                       args.lr, args.batch_size, args.seed, args.algo, args.mu)

    # final test evaluation, once, with the best round's weights
    model = make_model(args.model, X_test.shape[1], args.seed)
    model.set_weights(best["weights"])
    test_f1, test_auc = evaluate(model, X_test, y_test)
    print(f"\nbest round {best['round']} (val F1 {best['val_f1']:.4f})")
    print(f"TEST  F1 {test_f1:.4f}  AUC {test_auc:.4f}")

    extra = {"hospital_sizes": sizes,
             "channel_mean": None if mean is None else mean.tolist(),
             "channel_std": None if std is None else std.tolist()}
    save_results(args, extra, history, best, test_f1, test_auc)


def default_run_name(args):
    algo = "fedavg" if args.algo == "fedavg" else f"fedprox_mu{args.mu:g}"
    return f"{algo}_{args.mode}_{args.model}_E{args.E}_R{args.rounds}_lr{args.lr}_s{args.seed}"


def save_results(args, extra, history, best, test_f1, test_auc):
    run_name = args.run_name or default_run_name(args)
    out = os.path.join("results", run_name)
    os.makedirs(out, exist_ok=True)

    config = dict(vars(args))
    config.update(extra)
    config.update({"run_name": run_name, "metrics": METRICS_SOURCE})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    with open(os.path.join(out, "rounds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    summary = {"best_round": best["round"], "best_val_f1": best["val_f1"],
               "test_f1": test_f1, "test_auc": test_auc}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(out, "best_weights.npz"), *best["weights"])
    print(f"saved results to {out}/")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Simulated federated training (FedAvg or FedProx)")
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"])
    p.add_argument("--model", default="lr", choices=["lr", "nn"])
    p.add_argument("--E", type=int, default=1, help="local epochs per round")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--algo", default="fedavg", choices=["fedavg", "fedprox"])
    p.add_argument("--mu", type=float, default=0.0, help="FedProx penalty strength (fedprox only)")
    p.add_argument("--normalize", default="channel", choices=["channel", "none"],
                   help="channel: standardize pixels per colour channel using the training "
                        "data's mean/std (default); none: raw [0, 1]")
    p.add_argument("--run_name", default=None, help="folder name under results/ (auto if not given)")
    a = p.parse_args(argv)
    if a.E < 1 or a.rounds < 1:
        p.error("--E and --rounds must be at least 1")
    if a.mu < 0:
        p.error("--mu must be >= 0")
    if a.algo == "fedavg" and a.mu != 0:
        p.error("--mu only applies to --algo fedprox")
    return a


if __name__ == "__main__":
    run(parse_args())
