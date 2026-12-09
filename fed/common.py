"""
Pieces shared by the one-machine simulation (experiments/simulate_fedavg.py) and the
real networked programs (fed/server.py, fed/client.py).

Keeping them in one place means the simulation and the real system build the same
model, standardize the pixels the same way, train with the same random seeds and score
with the same metrics, so their results can be compared directly.

Nothing here touches the network. Only numpy and the project's own models are used.
"""
import os

import numpy as np

# ---------------------------------------------------------------------------
# Metrics: models/metrics.py if it exists, else temporary copies.
# ---------------------------------------------------------------------------
try:
    from models.metrics import auc, f1  # expected: f1(y_true, y_pred), auc(y_true, scores)
    METRICS_SOURCE = "models.metrics"
    USING_TEMPORARY_METRICS = False
except ImportError:
    METRICS_SOURCE = "TEMPORARY (fed/common.py)"
    USING_TEMPORARY_METRICS = True

    # ===== TEMPORARY: delete once models/metrics.py is pushed =====
    def f1(y_true, y_pred):
        """TEMPORARY. F1 for the tumor class (1). y_pred are 0/1 labels."""
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        if tp == 0:
            return 0.0
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        return float(2 * precision * recall / (precision + recall))

    def auc(y_true, scores):
        """TEMPORARY. ROC AUC = chance a random tumor image scores higher than a
        random non-tumor image (Mann-Whitney U), with ties counted as half."""
        y_true = np.asarray(y_true).astype(int)
        scores = np.asarray(scores, dtype=np.float64)
        n_pos = int(y_true.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
        ends = np.cumsum(counts)                 # rank of the last item in each tie group
        avg_rank = ends - (counts - 1) / 2.0     # 1-based average rank per group
        ranks = avg_rank[inverse]
        u = ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0
        return float(u / (n_pos * n_neg))
    # ===== end TEMPORARY ====================================================


def metrics_warning():
    """One line to print at the start of every run, so nobody forgets."""
    if USING_TEMPORARY_METRICS:
        return ("WARNING: USING TEMPORARY F1/AUC from fed/common.py "
                "(models/metrics.py not found)")
    return "metrics: models/metrics.py"


def evaluate(model, X, y):
    """(F1, AUC) of a model on (X, y). Tumor if probability >= 0.5."""
    probs = model.predict(X)
    preds = (probs >= 0.5).astype(int)
    return f1(y, preds), auc(y, probs)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_model(name, n_features, seed=0):
    """lr: models/logistic_regression.py (no L2; pos_weight is set per hospital in local_train).
    nn: models/neural_net.py. seed sets its random starting weights."""
    if name == "lr":
        from models.logistic_regression import LogisticRegression
        return LogisticRegression(n_features)
    if name == "nn":
        from models.neural_net import NeuralNetwork
        return NeuralNetwork(n_features, seed=seed)
    raise ValueError(f"unknown model: {name}")


def hospital_seed(seed, round_num, hospital_id):
    """Shuffle seed for one hospital in one round. Different every round and hospital,
    and the same in the simulation and the real system."""
    return seed * 100_000 + round_num * 100 + hospital_id


def local_train(model, X, y, epochs, lr, batch_size, seed, algo="fedavg", mu=0.0,
                global_weights=None):
    """One hospital's local training. Returns the list of per-epoch losses.

    fedavg:  the model's own train() (models/, unchanged).
    fedprox: fed/fedprox.py, the same loop plus the extra pull toward the global weights.
    """
    if hasattr(model, "pos_weight"):
        model.pos_weight = model.balanced_pos_weight(y)
    if algo == "fedavg":
        return model.train(X, y, epochs=epochs, lr=lr, batch_size=batch_size, seed=seed)
    if algo == "fedprox":
        from fed.fedprox import fedprox_train
        if global_weights is None:
            raise ValueError("fedprox needs the global weights the round started from")
        return fedprox_train(model, X, y, epochs, lr, batch_size, seed, mu, global_weights)
    raise ValueError(f"unknown algo: {algo}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_npz(path):
    """(X, y) from one .npz file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run: python -m data.partition --mode <mode> --n 4")
    with np.load(path) as d:
        return d["X"], d["y"]


def hospital_file(data_dir, mode, hospital_id):
    return os.path.join(data_dir, mode, f"hospital_{hospital_id}.npz")


# ---------------------------------------------------------------------------
# Colour-channel standardization, computed from the training data only
# ---------------------------------------------------------------------------
# Raw pixels are all positive (mean about 0.66), which makes gradient descent very slow:
# without standardizing, both models predict "not tumor" for every image (F1 = 0).
#
# The mean and std must come from the training data, which lives at the hospitals.
# Each hospital sends only 7 numbers about its images: per colour channel the sum of the
# pixel values and the sum of their squares, plus how many pixels it summed. The server
# adds these up, turns them into one mean and one std per channel, and sends those 6
# numbers back. No image, pixel or label ever leaves a hospital. The same 6 numbers are
# used for every hospital and for the validation and test sets.

N_CHANNELS = 3   # features are flattened from (28, 28, 3), so feature i is channel i % 3


def channel_summary(X, chunk=4096):
    """Per-channel sum and sum of squares of a hospital's pixels (float64), and the
    number of pixels per channel. Done in chunks so no big copy of X is made."""
    s = np.zeros(N_CHANNELS, dtype=np.float64)
    sq = np.zeros(N_CHANNELS, dtype=np.float64)
    for start in range(0, len(X), chunk):
        part = X[start:start + chunk].reshape(-1, N_CHANNELS).astype(np.float64)
        s += part.sum(axis=0)
        sq += (part * part).sum(axis=0)
    count = int(X.shape[0] * (X.shape[1] // N_CHANNELS))
    return {"channel_sum": s.tolist(), "channel_sqsum": sq.tolist(), "channel_count": count}


def combine_channel_summaries(summaries):
    """Hospitals' summaries -> (mean, std), each 3 float32 numbers.
    Same answer as computing the mean and std over all training pixels at once."""
    total = np.zeros(N_CHANNELS, dtype=np.float64)
    total_sq = np.zeros(N_CHANNELS, dtype=np.float64)
    count = 0
    for sm in summaries:
        total += np.asarray(sm["channel_sum"], dtype=np.float64)
        total_sq += np.asarray(sm["channel_sqsum"], dtype=np.float64)
        count += int(sm["channel_count"])
    if count == 0:
        raise ValueError("no pixels to compute the mean and std from")
    mean = total / count
    var = np.maximum(total_sq / count - mean ** 2, 1e-12)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def standardize_(X, mean, std):
    """(x - channel mean) / channel std, IN PLACE (no copy, to save memory).
    Returns X for convenience."""
    if X.dtype != np.float32 or not X.flags.c_contiguous:
        raise ValueError("standardize_ needs a C-contiguous float32 array")
    view = X.reshape(X.shape[0], -1, N_CHANNELS)   # a view: changes X itself
    view -= np.asarray(mean, dtype=np.float32)
    view /= np.asarray(std, dtype=np.float32)
    return X
