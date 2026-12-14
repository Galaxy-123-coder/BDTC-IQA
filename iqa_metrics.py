"""Signed image-level correlations and RMSE on normalized quality targets.

No regression is fitted on test labels and no absolute correlations are taken.
KLCC is Kendall tau-b, also commonly named KROCC/KRCC.
"""
import numpy as np
from scipy import stats

METRIC_NAMES = ('plcc', 'srcc', 'klcc', 'rmse')


def compute_metrics(pred, target):
    pred, target = np.asarray(pred, dtype=np.float64).ravel(), np.asarray(target, dtype=np.float64).ravel()
    if len(pred) != len(target) or len(target) < 2:
        raise ValueError('Metrics require at least two paired image-level observations.')
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(target)):
        raise ValueError('Non-finite predictions or labels.')
    result = {'rmse': float(np.sqrt(np.mean((pred - target)**2)))}
    if np.ptp(pred) == 0 or np.ptp(target) == 0:
        result.update(plcc=float('nan'), srcc=float('nan'), klcc=float('nan'))
    else:
        result.update(plcc=float(stats.pearsonr(pred, target)[0]),
                      srcc=float(stats.spearmanr(pred, target)[0]),
                      klcc=float(stats.kendalltau(pred, target)[0]))
    return {key: result[key] for key in METRIC_NAMES}


def summarize(results):
    # Sample standard deviation across all five seeds; never silently drop a run.
    return {key: {'mean': float(np.mean([r[key] for r in results])),
                  'std': float(np.std([r[key] for r in results], ddof=1))} for key in METRIC_NAMES}
