import numpy as np
import pytest

from models.logistic_regression import LogisticRegression

EPS = 1e-6
TOLERANCE = 1e-6


def _batch(n, n_features, tumor_share, signal, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < tumor_share).astype(np.float64)
    y[0], y[1] = 1, 0
    X = rng.normal(size=(n, n_features)) + signal * y[:, None]
    return X, y


def _float64_model(n_features, pos_weight, l2, seed=0):
    rng = np.random.default_rng(seed)
    model = LogisticRegression(n_features, l2=l2, pos_weight=pos_weight)
    model.w = rng.normal(scale=0.1, size=n_features)
    model.b = np.array([0.05])
    return model


def _exact_loss(model, X, y):
    p = 1.0 / (1.0 + np.exp(-(X @ model.w + model.b[0])))
    bce = -np.mean(model.pos_weight * y * np.log(p) + (1 - y) * np.log(1 - p))
    return bce + 0.5 * model.l2 * np.sum(model.w ** 2)


def _relative_error(a, b):
    return abs(a - b) / max(abs(a) + abs(b), 1e-12)


@pytest.mark.parametrize("pos_weight,l2", [(1.0, 0.0), (6.0, 0.0), (1.0, 0.1), (6.0, 0.1)])
def test_gradients_match_numerical_gradients(pos_weight, l2):
    X, y = _batch(40, 8, tumor_share=0.3, signal=0.5)
    model = _float64_model(8, pos_weight, l2)
    dw, db = model.gradients(X, y)

    for i in range(len(model.w)):
        model.w[i] += EPS
        up = _exact_loss(model, X, y)
        model.w[i] -= 2 * EPS
        down = _exact_loss(model, X, y)
        model.w[i] += EPS
        assert _relative_error((up - down) / (2 * EPS), dw[i]) < TOLERANCE

    model.b[0] += EPS
    up = _exact_loss(model, X, y)
    model.b[0] -= 2 * EPS
    down = _exact_loss(model, X, y)
    model.b[0] += EPS
    assert _relative_error((up - down) / (2 * EPS), db) < TOLERANCE


def test_wrong_gradient_is_caught():
    X, y = _batch(40, 8, tumor_share=0.3, signal=0.5)
    model = _float64_model(8, pos_weight=6.0, l2=0.0)
    dw, _ = model.gradients(X, y)
    model.pos_weight = 1.0
    model.w[0] += EPS
    up = _exact_loss(model, X, y)
    model.w[0] -= 2 * EPS
    down = _exact_loss(model, X, y)
    model.w[0] += EPS
    assert _relative_error((up - down) / (2 * EPS), dw[0]) > 1e-3


def test_balanced_pos_weight_is_negatives_over_positives():
    assert LogisticRegression.balanced_pos_weight(np.array([1, 0, 0, 0, 0, 1])) == 2.0
    assert LogisticRegression.balanced_pos_weight(np.array([0, 0, 0])) == 3.0


def test_training_lowers_the_loss():
    X, y = _batch(500, 10, tumor_share=0.5, signal=1.0)
    X = X.astype(np.float32)
    model = LogisticRegression(10)
    losses = model.train(X, y, epochs=10, lr=0.05, batch_size=32, seed=0)
    assert losses[-1] < losses[0]
    assert np.mean(model.predict_labels(X) == y) > 0.8


def test_tumor_weight_flags_more_tumors_on_imbalanced_data():
    X, y = _batch(2000, 10, tumor_share=0.1, signal=0.3)
    X = X.astype(np.float32)
    plain = LogisticRegression(10)
    weighted = LogisticRegression(10, pos_weight=LogisticRegression.balanced_pos_weight(y))
    plain.train(X, y, epochs=10, lr=0.01, batch_size=64, seed=0)
    weighted.train(X, y, epochs=10, lr=0.01, batch_size=64, seed=0)
    tumors = y == 1
    assert np.mean(plain.predict_labels(X)[tumors]) < 0.05
    assert np.mean(weighted.predict_labels(X)[tumors]) > 0.5


def test_get_and_set_weights_copy_the_arrays():
    model = LogisticRegression(4)
    saved = model.get_weights()
    model.w += 1.0
    assert np.all(saved[0] == 0.0)

    new = [np.ones(4, dtype=np.float32), np.ones(1, dtype=np.float32)]
    model.set_weights(new)
    new[0][0] = 99.0
    assert model.w[0] == 1.0
    assert model.num_weights() == 5
    assert model.weights_size_bytes() == 20
