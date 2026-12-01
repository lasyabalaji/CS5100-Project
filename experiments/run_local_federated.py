"""
Run the real networked system on one laptop: the server and N hospital clients as
separate processes, talking over TCP on 127.0.0.1. (Docker does the same thing with one
container per process; see fed/RUNNING.md.)

Every line of output is tagged with who printed it: [server], [h0], [h1], ...

Run:
  python -m experiments.run_local_federated --mode iid --model nn --E 1 --rounds 3
  # test a hospital that crashes after round 1, and one that hangs after round 1:
  python -m experiments.run_local_federated --rounds 3 --exit_hospital 3 --exit_after 1
  python -m experiments.run_local_federated --rounds 3 --hang_hospital 2 --hang_after 1 --timeout 60
"""
import argparse
import os
import subprocess
import sys
import threading
import time


def stream(proc, tag):
    for line in proc.stdout:
        print(f"[{tag}] {line.rstrip()}", flush=True)


def start(cmd, tag, threads):
    env = dict(os.environ)
    # Several processes share the laptop's cores; give each a fair share of BLAS threads
    # instead of every process grabbing all of them.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=env, bufsize=1)
    threading.Thread(target=stream, args=(proc, tag), daemon=True).start()
    return proc


def main(argv=None):
    p = argparse.ArgumentParser(description="Start the server and hospitals locally")
    p.add_argument("--mode", default="iid", choices=["iid", "label_skew", "size_skew"])
    p.add_argument("--model", default="nn", choices=["lr", "nn"])
    p.add_argument("--E", type=int, default=1)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--algo", default="fedavg", choices=["fedavg", "fedprox"])
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--n_hospitals", type=int, default=4)
    p.add_argument("--run_name", default=None)
    p.add_argument("--threads", type=int, default=0,
                   help="BLAS threads per process (0 = cores / hospitals)")
    p.add_argument("--exit_hospital", type=int, default=None, help="TEST: this hospital crashes...")
    p.add_argument("--exit_after", type=int, default=1, help="...after this many rounds")
    p.add_argument("--hang_hospital", type=int, default=None, help="TEST: this hospital hangs...")
    p.add_argument("--hang_after", type=int, default=1, help="...after this many rounds")
    a = p.parse_args(argv)

    threads = a.threads or max(1, (os.cpu_count() or 1) // a.n_hospitals)
    py = sys.executable
    server_cmd = [py, "-m", "fed.server", "--host", "127.0.0.1", "--port", str(a.port),
                  "--mode", a.mode, "--model", a.model, "--E", str(a.E), "--rounds", str(a.rounds),
                  "--lr", str(a.lr), "--batch_size", str(a.batch_size), "--seed", str(a.seed),
                  "--algo", a.algo, "--mu", str(a.mu), "--timeout", str(a.timeout),
                  "--n_hospitals", str(a.n_hospitals), "--connect_timeout", "300"]
    if a.run_name:
        server_cmd += ["--run_name", a.run_name]

    t0 = time.time()
    # the server evaluates while the hospitals wait, so it can use every core
    server = start(server_cmd, "server", os.cpu_count() or 1)
    time.sleep(1.0)   # not required (clients retry), just keeps the log tidy

    clients = []
    for k in range(a.n_hospitals):
        cmd = [py, "-m", "fed.client", "--host", "127.0.0.1", "--port", str(a.port),
               "--hospital_id", str(k), "--mode", a.mode]
        if k == a.exit_hospital:
            cmd += ["--exit_after", str(a.exit_after)]
        if k == a.hang_hospital:
            cmd += ["--hang_after", str(a.hang_after)]
        clients.append(start(cmd, f"h{k}", threads))

    try:
        server_code = server.wait()
        for c in clients:
            try:
                c.wait(timeout=30)
            except subprocess.TimeoutExpired:
                c.kill()
    except KeyboardInterrupt:
        for proc in [server, *clients]:
            proc.kill()
        raise
    time.sleep(0.5)   # let the output threads print the last lines
    print(f"[launcher] server exit code {server_code}, "
          f"hospital exit codes {[c.returncode for c in clients]}, "
          f"total {time.time() - t0:.1f}s")
    return server_code


if __name__ == "__main__":
    sys.exit(main())
