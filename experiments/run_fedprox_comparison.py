"""
FedAvg vs. FedProx (mu = 0.001, 0.01, 0.1) in the one-machine simulation.
NN, label_skew and size_skew, E = 5, 10 rounds, seed 0.

Runs each setting with experiments/simulate_fedavg.py, one after another (each run holds
all hospitals' data in memory), skips runs that already finished, then writes the table
to results/fedprox_comparison_table.md.

Run:  python -m experiments.run_fedprox_comparison
"""
import json
import os
import subprocess
import sys

MODES = ["label_skew", "size_skew"]
SETTINGS = [("fedavg", 0.0), ("fedprox", 0.001), ("fedprox", 0.01), ("fedprox", 0.1)]
MODEL, E, ROUNDS, LR, SEED = "nn", 5, 10, 0.01, 0


def run_name(mode, algo, mu):
    tag = "fedavg" if algo == "fedavg" else f"fedprox_mu{mu:g}"
    return f"{tag}_{mode}_{MODEL}_E{E}_R{ROUNDS}_lr{LR}_s{SEED}"


def main():
    rows = []
    for mode in MODES:
        for algo, mu in SETTINGS:
            name = run_name(mode, algo, mu)
            summary_path = os.path.join("results", name, "summary.json")
            if not os.path.exists(summary_path):
                cmd = [sys.executable, "-m", "experiments.simulate_fedavg", "--mode", mode,
                       "--model", MODEL, "--E", str(E), "--rounds", str(ROUNDS), "--lr", str(LR),
                       "--seed", str(SEED), "--algo", algo, "--run_name", name]
                if algo == "fedprox":
                    cmd += ["--mu", str(mu)]
                print(">>", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
            with open(summary_path) as f:
                s = json.load(f)
            rows.append((mode, algo, mu, s))

    lines = ["| split | algorithm | mu | best round | best val F1 | test F1 | test AUC |",
             "|---|---|---|---|---|---|---|"]
    for mode, algo, mu, s in rows:
        lines.append(f"| {mode} | {'FedAvg' if algo == 'fedavg' else 'FedProx'} | "
                     f"{'-' if algo == 'fedavg' else f'{mu:g}'} | {s['best_round']} | "
                     f"{s['best_val_f1']:.4f} | {s['test_f1']:.4f} | {s['test_auc']:.4f} |")
    table = "\n".join(lines)
    with open(os.path.join("results", "fedprox_comparison_table.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
