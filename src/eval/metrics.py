"""NaN-safe metric computation (single-class test partitions occur under P3)."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, average_precision_score,
                             matthews_corrcoef, confusion_matrix)


def compute_metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    yhat = (prob >= threshold).astype(int)
    single_class = len(np.unique(y_true)) < 2
    out = {
        "n_test": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "accuracy": float(accuracy_score(y_true, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, yhat)) if not single_class else float("nan"),
        "macro_f1": float(f1_score(y_true, yhat, average="macro", labels=[0, 1], zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if not single_class else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if not single_class else float("nan"),
        "pr_auc_minority": float(average_precision_score(1 - y_true, 1 - prob)) if not single_class else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, yhat)) if not single_class else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, yhat, labels=[0, 1]).tolist(),
        "single_class_test": bool(single_class),
    }
    return out
