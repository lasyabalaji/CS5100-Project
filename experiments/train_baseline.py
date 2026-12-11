"""
Train one model WITHOUT federation: centralized (all hospitals pooled) or a single hospital.
Works for both models, so Phase 3 has the same baselines for LR and the NN.

It uses the same helpers as the federated runs (fed/common.py), so the only difference
from federated training is that no weights are shared:
  - make_model():  the same LR and NN
  - local_train(): the same training loop. For LR this also sets the tumor weight
                   (#not tumor / #tumor) from the training data, exactly like each
                   hospital does in federated runs. The NN is unweighted, also like
                   its federated runs.
  - evaluate():    the same F1 (threshold 0.5) and AUC
Pixels are standardized per colour channel using the training data's own mean/std
(same as experiments/train_lr.py).

Every epoch: train one epoch, check validation F1, keep the best epoch.
At the end: the best epoch's weights are scored once on the test set.

Run:
  python -m experiments.train_baseline --model nn --setting centralized --epochs 50
  python -m experiments.train_baseline --model nn --setting hospital --mode label_skew --hospital 3
  python -m experiments.train_baseline --model lr --setting centralized     (lr defaults to 0.001)
  AI Disclosure: written with AI assistance
"""
import argparse
import json
import os
import time

import numpy as np

from data.hospital_data import load_hospital, load_pooled, load_split
from fed.common import (channel_summary, combine_channel_summaries, evaluate, local_train,
                        make_model, metrics_warning, standardize_)

DEFAULT_LR = {"lr": 0.001, "nn": 0.01}   # from the Phase 1 learning-rate checks


def load_train(setting, mode, hospital):
    if setting == "hospital":
        return load_hospital(mode, hospital)
    return load_pooled(mode)              # any split pools back to the same images


def run_name(args):
    where = "centralized" if args.setting == "centralized" else f"hospital{args.hospital}_{args.mode}"
    return f"baseline_{args.model}_{where}_ep{args.epochs}_lr{args.lr}_s{args.seed}"


def run(args):
    print(metrics_warning())
    X_train, y_train = load_train(args.setting, args.mode, args.hospital)
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    mean, std = combine_channel_summaries([channel_summary(X_train)])
    for X in (X_train, X_val, X_test):
        standardize_(X, mean, std)

    model = make_model(args.model, X_train.shape[1], args.seed)
    n_weights = int(sum(w.size for w in model.get_weights()))
    weight_bytes = int(sum(w.nbytes for w in model.get_weights()))

    print(f"model={args.model} setting={args.setting} mode={args.mode} hospital={args.hospital} "
          f"epochs={args.epochs} lr={args.lr} batch={args.batch_size} seed={args.seed}")
    print(f"train size {len(y_train)}, tumor share {y_train.mean():.3f}, "
          f"weights {n_weights} ({weight_bytes} bytes)")

    history = []
    best = {"epoch": 0, "val_f1": -1.0, "weights": model.get_weights()}
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        # one epoch at a time, with a different shuffle each epoch
        loss = local_train(model, X_train, y_train, 1, args.lr, args.batch_size,
                           args.seed * 1000 + epoch)[0]
        train_secs = time.time() - t0
        val_f1, val_auc = evaluate(model, X_val, y_val)
        history.append({"epoch": epoch, "train_loss": float(loss), "val_f1": val_f1,
                        "val_auc": val_auc, "train_seconds": train_secs})
        mark = ""
        if val_f1 > best["val_f1"]:
            best = {"epoch": epoch, "val_f1": val_f1, "weights": model.get_weights()}
            mark = "  <- best so far"
        print(f"epoch {epoch:3d}  loss {loss:.4f}  val F1 {val_f1:.4f}  "
              f"val AUC {val_auc:.4f}  ({train_secs:.1f}s){mark}")
        if not np.isfinite(loss):
            print("loss is not a number: learning rate is too big, stopping")
            break

    model.set_weights(best["weights"])
    test_f1, test_auc = evaluate(model, X_test, y_test)
    print(f"\nbest epoch {best['epoch']} (val F1 {best['val_f1']:.4f})")
    print(f"TEST  F1 {test_f1:.4f}  AUC {test_auc:.4f}")

    out = os.path.join("results", args.run_name or run_name(args))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    summary = {"best_epoch": best["epoch"], "best_val_f1": best["val_f1"],
               "test_f1": test_f1, "test_auc": test_auc,
               "n_weights": n_weights, "weight_bytes": weight_bytes,
               "mean_train_seconds_per_epoch": float(np.mean([h["train_seconds"] for h in history])),
               "train_size": int(len(y_train)), "train_tumor_share": float(y_train.mean()),
               "config": vars(args)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(out, "best_weights.npz"), *best["weights"])
    print(f"saved results to {out}/")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train LR or NN without federation")
    p.add_argument("--model", default="nn", choices=["lr", "nn"])
    p.add_argument("--setting", default="centralized", choices=["centralized", "hospital"])
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"])
    p.add_argument("--hospital", type=int, default=0, help="which hospital, for --setting hospital")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=None, help="default: 0.001 for lr, 0.01 for nn")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run_name", default=None, help="folder name under results/ (auto if not given)")
    a = p.parse_args(argv)
    if a.lr is None:
        a.lr = DEFAULT_LR[a.model]
    return a


if __name__ == "__main__":
    run(parse_args())