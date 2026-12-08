"""Train-cell-only median/min-max transform, preserving missing-modality masks."""
from __future__ import annotations

import warnings
import numpy as np


class FoldPreprocessor:
    """Fold-local per-gene EXP/CNV transform.

    Fit once on unique training feature identities, never on validation or test.
    Entirely missing modalities remain masked. An unobserved mutation gene
    is numerically zero after transformation, but its raw NaN is retained in
    the prepared data and coverage report; it is not a wild-type assertion.
    """

    def fit(self, tensor, mask, ids):
        x = np.asarray(tensor, dtype=np.float64)
        m = np.asarray(mask, dtype=bool)
        if x.ndim != 3 or x.shape[-1] != 3 or m.shape != (len(x), 3) or not len(x):
            raise ValueError("Expected nonempty [N,G,3] tensor and [N,3] mask")
        if len(ids) != len(x) or len(set(ids)) != len(ids):
            raise ValueError("Fit preprocessing on unique training feature identities")
        self.fit_ids = list(map(str, ids))
        self.gene_count = x.shape[1]
        values = np.where(m[:, None, 1:] & np.isfinite(x[:, :, 1:]), x[:, :, 1:], np.nan)
        self.finite_counts = np.isfinite(values).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(values, axis=0)
        self.medians = np.nan_to_num(median, nan=0.)
        filled = np.where(np.isfinite(values), values, self.medians)
        self.minima, self.maxima = filled.min(axis=0), filled.max(axis=0)
        self.constant = (self.maxima - self.minima) <= 1e-12
        return self

    def transform(self, tensor, mask):
        x = np.asarray(tensor, dtype=np.float64)
        m = np.asarray(mask, dtype=bool).copy()
        if x.shape[1:] != (self.gene_count, 3) or m.shape != (len(x), 3):
            raise ValueError("Preprocessor gene/mask shape mismatch")
        y = np.zeros(x.shape, dtype=np.float32)
        y[:, :, 0] = np.isfinite(x[:, :, 0]) & (x[:, :, 0] != 0)
        values = np.where(np.isfinite(x[:, :, 1:]), x[:, :, 1:], self.medians)
        span = np.where(self.constant, 1., self.maxima - self.minima)
        y[:, :, 1:] = np.where(self.constant, 0., np.clip((values - self.minima) / span, 0., 1.))
        y *= m[:, None, :]
        if not np.isfinite(y).all():
            raise ValueError("Non-finite transformed features")
        return y, m

    def state(self):
        return {"fit_ids": self.fit_ids, "gene_count": self.gene_count,
                **{k: getattr(self, k).tolist() for k in
                   ("medians", "minima", "maxima", "finite_counts", "constant")}}

    @classmethod
    def from_state(cls, state):
        obj = cls()
        obj.fit_ids, obj.gene_count = state["fit_ids"], state["gene_count"]
        for key in ("medians", "minima", "maxima", "finite_counts", "constant"):
            setattr(obj, key, np.asarray(state[key]))
        return obj
