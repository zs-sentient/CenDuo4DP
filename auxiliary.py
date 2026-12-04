from __future__ import annotations

from typing import Any, Mapping, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TOPK = 30
EPS = 1e-12

class MLPPointwiseReranker(nn.Module):
    """Exact architecture from train_v3_pointwise_reranker.py."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

class MLPNewOnsetReranker(nn.Module):
    """Exact architecture from train_v3_new_onset_reranker.py."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def group_minmax_norm(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if len(array) % TOPK:
        raise RuntimeError("Group normalization requires complete Top-30 groups")
    matrix = array.reshape(-1, TOPK)
    minimum = matrix.min(axis=1, keepdims=True)
    maximum = matrix.max(axis=1, keepdims=True)
    normalized = (matrix - minimum) / (maximum - minimum + EPS)
    return normalized.astype(np.float32).reshape(-1)

def apply_new_hybrid_arrays(
    *,
    raw_score_norm: np.ndarray,
    score_new_branch: np.ndarray,
    candidate_seen_in_history: np.ndarray,
    alpha: float,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    branch_norm = group_minmax_norm(score_new_branch)
    hybrid = (
        float(alpha) * np.asarray(raw_score_norm, dtype=np.float32)
        + (1.0 - float(alpha)) * branch_norm
        - float(gamma) * np.asarray(candidate_seen_in_history, dtype=np.float32)
    ).astype(np.float32)
    return hybrid, branch_norm

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

class V4CandidateGate(nn.Module):
    def __init__(
        self,
        all_dim: int,
        new_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.overall = MLP(all_dim, hidden_dim, dropout)
        self.new = MLP(new_dim, hidden_dim, dropout)
        self.gate = MLP(all_dim, hidden_dim, dropout)

    def forward(self, x_all: torch.Tensor, x_new: torch.Tensor):
        score_overall = self.overall(x_all)
        score_new = self.new(x_new)
        gate_logit = self.gate(x_all)
        gate = torch.sigmoid(gate_logit)
        score_final = gate * score_overall + (1.0 - gate) * score_new
        return score_final, score_overall, score_new, gate_logit, gate
