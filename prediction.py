from __future__ import annotations

import numpy as np
import torch
from .student import calibrated_fusion


def residual_fusion(model_score, standardized_initial_score, residual_weight):
    return (np.asarray(model_score, dtype=np.float32)
            + float(residual_weight) * np.asarray(standardized_initial_score, dtype=np.float32)).astype(np.float32)


@torch.no_grad()
def predict_top10(model, features, mask, raw_score, raw_mean, raw_std,
                  residual_weight, branch_scale=1.0, gate_temperature=1.0):
    """Return scores and candidate positions, not patient identifiers.

    Parameters fitted on training data must be supplied by the caller.
    """
    model.eval()
    outputs = model(features, mask)
    fused, _, _, _ = calibrated_fusion(outputs, mask, branch_scale, gate_temperature)
    score = residual_fusion(fused.detach().cpu().numpy(),
                            ((np.asarray(raw_score, dtype=np.float32) - raw_mean) / raw_std),
                            residual_weight)
    valid = mask.detach().cpu().numpy() > 0
    if np.any(valid.sum(axis=1) < 10):
        raise ValueError("Each group must have at least ten valid candidates.")
    score = np.where(valid, score, -np.inf)
    order = np.argsort(-score.astype(np.float64), axis=1, kind="stable")
    return score, order[:, :10]
