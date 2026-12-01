"""
End-to-end checks of the real server (fed/server.py) and hospitals (fed/client.py) over
TCP on this machine, with tiny made-up data so they run in a few seconds.

Run:  python -m fed.test_server_client
(also works with pytest if it is installed: pytest fed/)
"""
import csv
import json
import os
import tempfile
import threading

import numpy as np

import fed.client as client
from experiments.simulate_fedavg import federated_training
from fed.common import channel_summary, combine_channel_summaries, standardize_
from fed.server import Server, parse_args as server_args

N_HOSPITALS = 3
D = 24                                       # divisible by 3 colour channels


def _make_data(root):
    rng = np.random.default_rng(0)

    def split(n, pos_share):
        y = (rng.random(n) < pos_share).astype(np.int64)
        X = rng.random((n, D)).astype(np.float32) * 0.6 + 0.2
        X[y == 1] += 0.15
        return X, y

    os.makedirs(os.path.join(root, "iid"))
    for k in range(N_HOSPITALS):
        X, y = split(100 + 50 * k, 0.2 + 0.1 * k)
        np.savez(os.path.join(root, "iid", f"hospital_{k}.npz"), X=X, y=y)
    for name in ("val", "test"):
        X, y = split(80, 0.3)
        np.savez(os.path.join(root, f"{name}.npz"), X=X, y=y)


def _run_system(root, model="lr", rounds=3, extra_server=(), client_extra=None):
    """Start the server and N hospitals in threads; return the server's results folder."""
    results = os.path.join(root, "results")
    server = Server(server_args(["--host", "127.0.0.1", "--port", "0", "--mode", "iid",
                                 "--model", model, "--E", "2", "--rounds", str(rounds),
                                 "--n_hospitals", str(N_HOSPITALS), "--lr", "0.05",
                                 "--batch_size", "16", "--connect_timeout", "30",
                                 "--data_dir", root, "--results_dir", results,
                                 "--run_name", "t", *extra_server]))
    st = threading.Thread(target=server.run)
    st.start()
    assert server.ready.wait(30), "server did not start"
    threads = []
    for k in range(N_HOSPITALS):
        argv = ["--port", str(server.port), "--hospital_id", str(k), "--mode", "iid",
                "--data_dir", root, *((client_extra or {}).get(k, []))]
        t = threading.Thread(target=client.run, args=(client.parse_args(argv),))
        t.start()
        threads.append(t)
    st.join(120)
    for t in threads:
        t.join(30)
    assert not st.is_alive(), "server did not finish"
    return os.path.join(results, "server_t")


def _simulate(root, model, rounds, algo="fedavg", mu=0.0):
    hospitals = [dict(np.load(os.path.join(root, "iid", f"hospital_{k}.npz")))
                 for k in range(N_HOSPITALS)]
    hospitals = [(h["X"], h["y"]) for h in hospitals]
    val = np.load(os.path.join(root, "val.npz"))
    X_val, y_val = val["X"], val["y"]
    mean, std = combine_channel_summaries([channel_summary(X) for X, _ in hospitals])
    for X, _ in hospitals:
        standardize_(X, mean, std)
    standardize_(X_val, mean, std)
    return federated_training(hospitals, X_val, y_val, model, 2, rounds, 0.05, 16, 0,
                              algo, mu, log=lambda *_: None)


def test_network_run_matches_simulation():
    for model, algo, mu in [("lr", "fedavg", 0.0), ("nn", "fedavg", 0.0), ("nn", "fedprox", 0.1)]:
        with tempfile.TemporaryDirectory() as root:
            _make_data(root)
            out = _run_system(root, model=model, extra_server=["--algo", algo, "--mu", str(mu)])
            _, best = _simulate(root, model, 3, algo, mu)
            with open(os.path.join(out, "summary.json")) as f:
                summary = json.load(f)
            with np.load(os.path.join(out, "best_weights.npz")) as w:
                net = [w[f"arr_{i}"] for i in range(len(w.files))]
            assert summary["best_round"] == best["round"], (model, algo)
            for a, b in zip(net, best["weights"]):
                assert np.allclose(a, b, atol=1e-6), (model, algo)


def test_hung_hospital_times_out_and_training_continues():
    with tempfile.TemporaryDirectory() as root:
        _make_data(root)
        out = _run_system(root, rounds=3, extra_server=["--timeout", "3"],
                          client_extra={1: ["--hang_after", "1"]})
        with open(os.path.join(out, "rounds.csv")) as f:
            rows = list(csv.DictReader(f))
        assert [r["n_replied"] for r in rows] == ["3", "2", "2"]
        assert "1: timeout" in rows[1]["missing"]
        assert "1: not connected" in rows[2]["missing"]


def test_crashed_hospital_is_logged():
    with tempfile.TemporaryDirectory() as root:
        _make_data(root)
        out = _run_system(root, rounds=3, client_extra={2: ["--exit_after", "2"]})
        with open(os.path.join(out, "summary.json")) as f:
            summary = json.load(f)
        assert summary["rounds_run"] == 3
        assert summary["rounds_with_missing_hospitals"] == [3]


def test_client_reads_only_its_own_file():
    opened = []
    real = client.load_npz
    client.load_npz = lambda path: opened.append(os.path.normpath(path)) or real(path)
    try:
        with tempfile.TemporaryDirectory() as root:
            _make_data(root)
            _run_system(root, rounds=1)
            expected = {os.path.normpath(os.path.join(root, "iid", f"hospital_{k}.npz"))
                        for k in range(N_HOSPITALS)}
            assert sorted(opened) == sorted(expected)     # each file once, nothing else
    finally:
        client.load_npz = real


if __name__ == "__main__":
    test_network_run_matches_simulation()
    test_hung_hospital_times_out_and_training_continues()
    test_crashed_hospital_is_logged()
    test_client_reads_only_its_own_file()
    print("all server/client tests passed")
