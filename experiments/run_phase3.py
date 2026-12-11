"""
Phase 3: every run for the main comparison, one after another.

For each seed and each model (LR, NN):
  - centralized, once (it does not depend on the split)
  - for each split (iid, label_skew, size_skew):
      - federated (FedAvg), E local epochs per round, BUDGET / E rounds
      - each of the 4 hospitals alone, BUDGET epochs
Each run saves its own folder under results/. A run whose summary.json already exists is
skipped, so you can stop this (Ctrl+C) and start it again without losing finished runs.

First make the hospital files for all three splits:
  python -m data.partition --mode iid --n 4      (and label_skew, size_skew)

Run:
  python -m experiments.run_phase3 --seeds 0                 # one seed, about 1 hour
  python -m experiments.run_phase3 --seeds 0 1 2             # three seeds
  python -m experiments.run_phase3 --seeds 0 --budget 2      # quick test that it all works
  AI Disclosure: written with AI assistance
"""
import argparse
import os
import time

from experiments import simulate_fedavg, train_baseline

LR = {"lr": 0.001, "nn": 0.01}            # Phase 1 learning rates
SPLITS = ["iid", "label_skew", "size_skew"]
N_HOSPITALS = 4


def done(name):
    return os.path.exists(os.path.join("results", name, "summary.json"))


def main(a):
    runs = []
    for seed in a.seeds:
        for model in a.models:
            lr = LR[model]
            runs.append(("baseline", ["--model", model, "--setting", "centralized",
                                      "--epochs", a.budget, "--lr", lr, "--seed", seed]))
            for split in SPLITS:
                runs.append(("federated", ["--mode", split, "--model", model, "--E", a.E,
                                           "--rounds", a.budget // a.E, "--lr", lr,
                                           "--seed", seed]))
                for h in range(N_HOSPITALS):
                    runs.append(("baseline", ["--model", model, "--setting", "hospital",
                                              "--mode", split, "--hospital", h,
                                              "--epochs", a.budget, "--lr", lr, "--seed", seed]))

    start = time.time()
    for i, (kind, argv) in enumerate(runs, 1):
        argv = [str(x) for x in argv]
        if kind == "baseline":
            args = train_baseline.parse_args(argv)
            name = train_baseline.run_name(args)
        else:
            args = simulate_fedavg.parse_args(argv)
            name = simulate_fedavg.default_run_name(args)
        if done(name):
            print(f"[{i}/{len(runs)}] skip (already done): {name}")
            continue
        print(f"\n[{i}/{len(runs)}] {name}   ({(time.time() - start) / 60:.1f} min so far)")
        (train_baseline if kind == "baseline" else simulate_fedavg).run(args)
    print(f"\nall {len(runs)} runs finished in {(time.time() - start) / 60:.1f} min")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run every Phase 3 experiment")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--models", nargs="+", default=["lr", "nn"], choices=["lr", "nn"])
    p.add_argument("--E", type=int, default=1, help="local epochs per round (federated)")
    p.add_argument("--budget", type=int, default=50,
                   help="epochs per run; federated uses budget / E rounds")
    a = p.parse_args(argv)
    if a.budget % a.E:
        p.error("--budget must be divisible by --E")
    return a


if __name__ == "__main__":
    main(parse_args())