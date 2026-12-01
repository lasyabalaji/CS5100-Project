"""
FedProx local training (Li et al., 2020, https://arxiv.org/abs/1812.06127), written by hand.

In FedAvg each hospital just minimizes its own loss. With very different data at each
hospital (label skew), the local models can drift far from each other during the E local
epochs, and the average of drifted models can be worse than any of them.

FedProx adds a penalty that keeps each hospital close to the global weights w_global it
received at the start of the round:

    local loss = data loss + (mu / 2) * ||w - w_global||^2

The gradient of the extra term is mu * (w - w_global), so every gradient step becomes

    w <- w - lr * (data gradient + mu * (w - w_global))

mu = 0 is exactly FedAvg. Bigger mu = hospitals stay closer to the global model.

Why this file exists: the models' train() methods (models/, Abdullah's code) do not accept
an extra gradient term, and we don't change teammates' files. So this file repeats each
model's mini-batch loop exactly (same shuffle, same batches, same update order) and adds
the FedProx term. It uses the models' own gradient code:
    NeuralNetwork:       model._forward, model._backward, model.loss
    LogisticRegression:  model.gradients, model.loss
fed/test_fedprox.py checks that with mu = 0 this gives bit-for-bit the same weights as
the model's own train(); if Abdullah's train() ever changes, that test will fail.
"""
import numpy as np


def fedprox_train(model, X, y, epochs, lr, batch_size, seed, mu, global_weights):
    """Train `model` in place with the FedProx penalty. Returns the average data loss
    (without the penalty, so it is comparable with FedAvg) for each epoch."""
    if mu < 0:
        raise ValueError("mu must be >= 0")
    global_weights = [np.asarray(w, dtype=np.float32) for w in global_weights]
    if hasattr(model, "_forward") and hasattr(model, "_backward"):
        return _train_nn(model, X, y, epochs, lr, batch_size, seed, mu, global_weights)
    if hasattr(model, "gradients"):
        return _train_lr(model, X, y, epochs, lr, batch_size, seed, mu, global_weights)
    raise TypeError(f"fedprox_train does not know how to train {type(model).__name__}")


def _train_nn(model, X, y, epochs, lr, batch_size, seed, mu, global_weights):
    """Same loop as NeuralNetwork.train in models/neural_net.py, plus the FedProx term."""
    rng = np.random.default_rng(seed)
    n = len(X)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            p, cache = model._forward(X[idx])
            total += model.loss(p, y[idx]) * len(idx)
            grads = model._backward(cache, y[idx])
            params = [model.W1, model.b1, model.W2, model.b2, model.W3, model.b3]
            for param, grad, w_global in zip(params, grads, global_weights):
                grad = grad + mu * (param - w_global)     # FedProx: extra mu * (w - w_global)
                param -= lr * grad                         # in place, updates the model
        losses.append(total / n)
    return losses


def _train_lr(model, X, y, epochs, lr, batch_size, seed, mu, global_weights):
    """Same loop as LogisticRegression.train in models/logistic_regression.py,
    plus the FedProx term."""
    w_global, b_global = global_weights
    rng = np.random.default_rng(seed)
    y = y.astype(np.float32)
    n = len(y)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            X_batch, y_batch = X[idx], y[idx]
            dw, db = model.gradients(X_batch, y_batch)
            dw = dw + mu * (model.w - w_global)            # FedProx term for w
            db = db + mu * (model.b[0] - b_global[0])      # FedProx term for b
            model.w -= (lr * dw).astype(np.float32)
            model.b -= np.float32(lr * db)
            total += model.loss(X_batch, y_batch) * len(idx)
        losses.append(total / n)
    return losses
