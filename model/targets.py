"""Fold-local IC50 labels with a leakage-safe THERAPI-style pIC50 rule."""
import numpy as np
from .common import row_hash


def pic50(values, route):
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('IC50 values must be finite native log targets')
    if route == 'coderdata':
        return 6.0 - x
    raise ValueError('Unknown IC50 route: ' + str(route))


def fit_threshold(frame, roles, route):
    part = frame.loc[roles['pretrain']]
    if part.empty or part.is_brca.any():
        raise ValueError('Threshold fit requires nonempty non-BRCA pretrain updates only')
    values = pic50(part.response.to_numpy(), route)
    # The cited cell-line protocol is drug-specific: a sample is responsive
    # when its pIC50 is above that drug's mean across cell lines. LDO can
    # contain drugs absent from source training; those thresholds cannot be
    # estimated from held-out labels, so use the source global mean only as
    # an explicit leakage-safe fallback.
    drug_ids = part.drug_id.astype(str).to_numpy()
    thresholds = {}
    counts = {}
    for drug_id in sorted(set(drug_ids)):
        selected = values[drug_ids == drug_id]
        thresholds[drug_id] = float(selected.mean())
        counts[drug_id] = int(len(selected))
    tau = float(values.mean())
    ids = part.row_id.astype(str).tolist()
    return {'rule': 'THERAPI per-drug training-only pIC50 mean v2',
            'route': route, 'fit_role': 'pretrain', 'fit_rows': len(ids),
            'fit_row_ids': ids, 'fit_row_ids_sha256': row_hash(ids),
            'threshold_pic50': tau,
            'threshold_pic50_by_drug': thresholds,
            'fit_rows_by_drug': counts,
            'unseen_drug_fallback': 'source-training global pIC50 mean',
            'positive': 'pIC50 > drug-specific threshold; unseen drugs use source global threshold',
            'ties': 'nonresponsive (0)', 'frozen_before_finetuning': True,
            'therapi_drugwise_mean_rule': True,
            'original_THERAPI_full_cohort_threshold_reproduced': False,
            'training_only_adaptation': 'thresholds use source pretrain rows only',
            'heldout_drug_labels_do_not_fit_threshold': True}


def labels(frame, route, task, threshold=None):
    if task == 'regression':
        return frame.response.to_numpy(dtype=np.float32)
    if task != 'binary_pic50' or threshold is None:
        raise ValueError('binary_pic50 requires the saved source-training threshold')
    if threshold['route'] != route:
        raise ValueError('Threshold route mismatch')
    drug_ids = frame.drug_id.astype(str).to_numpy()
    by_drug = threshold.get('threshold_pic50_by_drug', {})
    fallback = float(threshold['threshold_pic50'])
    cutoffs = np.asarray([by_drug.get(drug_id, fallback) for drug_id in drug_ids], dtype=np.float64)
    return (pic50(frame.response.to_numpy(), route) > cutoffs).astype(np.float32)
