import argparse
import os

import numpy as np

from data.hospital_data import load_pooled, load_split
from fed.common import channel_summary, combine_channel_summaries, standardize_
from models.logistic_regression import LogisticRegression
from models.metrics import auc, f1


def train(X, y, X_val, y_val, pos_weight, epochs, lr, batch_size, seed):
    model = LogisticRegression(X.shape[1], pos_weight=pos_weight)
    best = {"val_f1": -1.0, "epoch": 0, "weights": model.get_weights()}
    for epoch in range(1, epochs + 1):
        model.train(X, y, epochs=1, lr=lr, batch_size=batch_size, seed=seed * 1000 + epoch)
        val_f1 = f1(y_val, model.predict(X_val) >= 0.5)
        if val_f1 > best["val_f1"]:
            best = {"val_f1": val_f1, "epoch": epoch, "weights": model.get_weights()}
    best_model = LogisticRegression(X.shape[1], pos_weight=pos_weight)
    best_model.set_weights(best["weights"])
    return model, best_model, best["epoch"]


def scores(model, X, y, threshold):
    p = model.predict(X)
    flagged = p >= threshold
    return {"f1": f1(y, flagged), "auc": auc(y, p), "flagged": float(np.mean(flagged)),
            "tumors_found": float(np.mean(flagged[y == 1]))}


def table(rows):
    lines = ["| Model | Threshold | Test F1 | Test AUC | Images flagged tumor | Tumors found |",
             "|---|---|---|---|---|---|"]
    for name, threshold, results in rows:
        m = {k: np.mean([r[k] for r in results]) for k in results[0]}
        lines.append(f"| {name} | {threshold:.3f} | {m['f1']:.3f} | {m['auc']:.3f} | "
                     f"{m['flagged']:.1%} | {m['tumors_found']:.1%} |")
    return lines


def run(args):
    X, y = load_pooled(args.mode)
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    mean, std = combine_channel_summaries([channel_summary(X)])
    for A in (X, X_val, X_test):
        standardize_(A, mean, std)

    w = LogisticRegression.balanced_pos_weight(y)
    shifted = 1.0 / (1.0 + w)
    final = {"unweighted": [], "unweighted_shifted": [], "weighted": []}
    best = {"unweighted": [], "weighted": []}
    best_epochs = {"unweighted": [], "weighted": []}
    for seed in args.seeds:
        for name, pos_weight in (("unweighted", 1.0), ("weighted", w)):
            last, chosen, epoch = train(X, y, X_val, y_val, pos_weight, args.epochs, args.lr,
                                        args.batch_size, seed)
            final[name].append(scores(last, X_test, y_test, 0.5))
            best[name].append(scores(chosen, X_test, y_test, 0.5))
            best_epochs[name].append(epoch)
            if name == "unweighted":
                final["unweighted_shifted"].append(scores(last, X_test, y_test, shifted))
            print(f"seed {seed} {name}: best epoch {epoch}")

    def epochs_text(name):
        return ", ".join(str(e) for e in best_epochs[name])

    lines = [
        "# Logistic regression with and without the tumor weight",
        "",
        f"Made by `python -m experiments.lr_tumor_weight`. Centralized (all {len(y):,} training "
        f"images, {np.mean(y):.1%} tumor), pixels standardized per colour channel, learning rate "
        f"{args.lr}, batch {args.batch_size}. Test-set numbers, mean over seeds "
        f"{', '.join(map(str, args.seeds))}. The weighted model uses pos_weight = "
        f"#not tumor / #tumor = {w:.2f}, the same as every LR run in `results/final_results.md`.",
        "",
        f"## After all {args.epochs} epochs",
        "",
        *table([("unweighted", 0.5, final["unweighted"]),
                ("unweighted", shifted, final["unweighted_shifted"]),
                ("weighted", 0.5, final["weighted"])]),
        "",
        f"The middle row moves the unweighted model's cut-off from 0.5 to 1 / (1 + {w:.2f}) = "
        f"{shifted:.3f}, the cut-off the weight is equivalent to for a fully converged model.",
        "",
        "## Best epoch by validation F1 (how `results/final_results.md` picks)",
        "",
        *table([("unweighted", 0.5, best["unweighted"]),
                ("weighted", 0.5, best["weighted"])]),
        "",
        f"Best epochs: unweighted {epochs_text('unweighted')}; weighted {epochs_text('weighted')}.",
        "",
    ]
    out = os.path.join("results", "lr_tumor_weight.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"saved {out}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Logistic regression with vs. without the tumor weight")
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
