"""
Checks for FedProx (fed/fedprox.py).

Run:  python -m fed.test_fedprox
(also works with pytest if it is installed: pytest fed/)
"""
import numpy as np

from experiments.simulate_fedavg import federated_training
from fed.common import make_model
from fed.fedprox import fedprox_train


def _data(n=300, d=24, seed=0, pos_share=0.3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (rng.random(n) < pos_share).astype(np.int64)
    X[y == 1] += 0.5                       # make it learnable
    return X, y


def _same(a_list, b_list):
    return all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(a_list, b_list))


def test_mu_zero_matches_model_train_exactly():
    """FedProx with mu = 0 must be bit-for-bit the model's own train()."""
    X, y = _data()
    for name in ("nn", "lr"):
        plain = make_model(name, X.shape[1], seed=3)
        prox = make_model(name, X.shape[1], seed=3)
        start = plain.get_weights()
        # 300 is not a multiple of 64, so the last short batch is tested too
        loss_a = plain.train(X, y, epochs=3, lr=0.05, batch_size=64, seed=11)
        loss_b = fedprox_train(prox, X, y, 3, 0.05, 64, 11, 0.0, start)
        assert _same(plain.get_weights(), prox.get_weights()), name
        assert loss_a == loss_b, name


def test_one_step_has_the_extra_gradient():
    """One full-batch step: w_prox = w_fedavg - lr * mu * (w_start - w_global)."""
    X, y = _data(n=50)
    lr, mu = 0.1, 0.5
    for name in ("nn", "lr"):
        base = make_model(name, X.shape[1], seed=1)
        w_global = [w + 0.3 for w in base.get_weights()]   # global differs from the start point
        w_start = base.get_weights()

        plain = make_model(name, X.shape[1], seed=1)
        plain.train(X, y, epochs=1, lr=lr, batch_size=len(X), seed=0)
        prox = make_model(name, X.shape[1], seed=1)
        fedprox_train(prox, X, y, 1, lr, len(X), 0, mu, w_global)

        for wp, wa, w0, wg in zip(prox.get_weights(), plain.get_weights(), w_start, w_global):
            expected = wa - lr * mu * (w0 - wg)
            assert np.allclose(wp, expected, atol=1e-6), name


def test_bigger_mu_stays_closer_to_global():
    X, y = _data()
    dists = []
    for mu in (0.0, 0.1, 1.0, 5.0):
        m = make_model("nn", X.shape[1], seed=0)
        w_global = m.get_weights()
        fedprox_train(m, X, y, 5, 0.05, 32, 0, mu, w_global)
        dists.append(sum(float(np.sum((a - b) ** 2)) for a, b in zip(m.get_weights(), w_global)))
    assert all(a > b for a, b in zip(dists, dists[1:])), dists


def test_federated_fedprox_mu_zero_equals_fedavg():
    """A whole federated run (3 hospitals, 3 rounds): FedProx with mu = 0 == FedAvg."""
    hospitals = [_data(n=120 + 40 * k, seed=k, pos_share=0.1 + 0.2 * k) for k in range(3)]
    X_val, y_val = _data(n=100, seed=9)
    for name in ("nn", "lr"):
        args = dict(model_name=name, E=2, rounds=3, lr=0.05, batch_size=32, seed=0,
                    log=lambda *_: None)
        hist_a, best_a = federated_training(hospitals, X_val, y_val, algo="fedavg", mu=0.0, **args)
        hist_b, best_b = federated_training(hospitals, X_val, y_val, algo="fedprox", mu=0.0, **args)
        assert best_a["round"] == best_b["round"] and best_a["val_f1"] == best_b["val_f1"], name
        assert _same(best_a["weights"], best_b["weights"]), name
        for a, b in zip(hist_a, hist_b):
            assert a["val_f1"] == b["val_f1"] and a["mean_local_loss"] == b["mean_local_loss"], name


def test_fedprox_with_mu_changes_the_result():
    hospitals = [_data(n=150, seed=k, pos_share=0.1 + 0.3 * k) for k in range(2)]
    X_val, y_val = _data(n=100, seed=9)
    args = dict(model_name="nn", E=3, rounds=2, lr=0.05, batch_size=32, seed=0, log=lambda *_: None)
    _, best_a = federated_training(hospitals, X_val, y_val, algo="fedavg", mu=0.0, **args)
    _, best_b = federated_training(hospitals, X_val, y_val, algo="fedprox", mu=1.0, **args)
    assert not _same(best_a["weights"], best_b["weights"])


if __name__ == "__main__":
    test_mu_zero_matches_model_train_exactly()
    test_one_step_has_the_extra_gradient()
    test_bigger_mu_stays_closer_to_global()
    test_federated_fedprox_mu_zero_equals_fedavg()
    test_fedprox_with_mu_changes_the_result()
    print("all fedprox tests passed")
