"""Endpoint-specific test metrics without undefined-value substitutions."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from scipy.stats import pearsonr, spearmanr


def metrics(target, output, task):
    y, out = np.asarray(target, dtype=float), np.asarray(output, dtype=float)
    if y.shape != out.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(out).all():
        raise ValueError('Metrics require nonempty aligned finite labels/predictions')
    if task == 'binary_pic50':
        p = expit(out)
        prediction = p >= 0.5
        result = {'n': len(y), 'accuracy': float(accuracy_score(y, prediction)),
                  'F1': float(f1_score(y, prediction, zero_division=0)),
                  'BCE': float(np.mean(np.logaddexp(0, out) - y * out)),
                  'decision_probability': 0.5}
        if len(np.unique(y)) != 2:
            result.update(AUROC=None, AUPRC=None, undefined_reason='single class in this evaluation role')
        else:
            result.update(AUROC=float(roc_auc_score(y, p)), AUPRC=float(average_precision_score(y, p)))
        return result
    result = {'n': len(y), 'RMSE': float(np.sqrt(mean_squared_error(y, out))),
              'MSE': float(mean_squared_error(y, out)), 'MAE': float(mean_absolute_error(y, out))}
    if len(y) < 2 or np.ptp(y) == 0:
        result.update(R2=None, PCC=None, SCC=None, undefined_reason='fewer than two samples or constant target')
    else:
        result['R2'] = float(r2_score(y, out))
        result['PCC'] = float(pearsonr(y, out).statistic) if np.ptp(out) > 0 else None
        result['SCC'] = float(spearmanr(y, out).statistic) if np.ptp(out) > 0 else None
    return result
