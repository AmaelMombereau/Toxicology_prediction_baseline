import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

def multilabel_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    scores = []
    for k in range(y_true.shape[1]):
        yk = y_true[:, k]
        pk = y_prob[:, k]
        if len(np.unique(yk)) < 2:
            continue
        try:
            scores.append(roc_auc_score(yk, pk))
        except Exception:
            pass
    return float(np.mean(scores)) if scores else float("nan")

def multilabel_aupr(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    scores = []
    for k in range(y_true.shape[1]):
        yk = y_true[:, k]
        pk = y_prob[:, k]
        if len(np.unique(yk)) < 2:
            continue
        scores.append(average_precision_score(yk, pk))
    return float(np.mean(scores)) if scores else float("nan")

def bce(y_true, y_prob):
    return log_loss(y_true, y_prob, labels=[0, 1])
