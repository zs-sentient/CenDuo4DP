from __future__ import annotations

from typing import Any, Mapping, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class ExposureAwareListwiseReranker(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        nhead: int = 4,
        num_layers: int = 1,
    ):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            # norm_first=True already prevents PyTorch from using the nested
            # tensor fast path. Disable the unused optimization explicitly so
            # PyTorch does not emit a misleading performance warning.
            enable_nested_tensor=False,
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.exposure_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        hidden = self.input(x)
        padding = mask <= 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding)
        scores = self.score_head(hidden).squeeze(-1)
        scores = scores.masked_fill(padding, -1e9)
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denominator
        exposure = torch.sigmoid(
            self.exposure_head(pooled).squeeze(-1)
        )
        return scores, exposure

def masked_logsumexp(
    scores: torch.Tensor,
    mask: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    return torch.logsumexp(
        scores.masked_fill(mask <= 0, -1e9), dim=dim
    )

def soft_topk_novel_mass(scores, seen, mask, k=10, tau=0.35):
    probabilities = torch.softmax(
        scores.masked_fill(mask <= 0, -1e9) / tau, dim=1
    )
    unseen = (seen <= 0.5).float() * mask
    soft_count = k * (probabilities * unseen).sum(dim=1)
    return soft_count, soft_count / float(k)

def compute_loss(
    scores,
    exposure_ratio_pred,
    y,
    seen,
    mask,
    novel_need_ratio,
    has_novel,
    cfg,
):
    valid = mask > 0
    unseen = (seen <= 0.5) & valid
    positive = (y > 0.5) & valid
    negative = (y <= 0.5) & valid
    novel_positive = positive & unseen

    bce = F.binary_cross_entropy_with_logits(
        scores.masked_fill(~valid, 0.0), y, reduction="none"
    )
    weight = torch.ones_like(y)
    weight = weight + positive.float() * (cfg["pos_weight"] - 1.0)
    weight = weight * torch.where(
        novel_positive,
        torch.tensor(cfg["novel_pos_boost"], device=y.device),
        torch.tensor(1.0, device=y.device),
    )
    weight = weight * torch.where(
        unseen & negative,
        torch.tensor(cfg["novel_neg_weight"], device=y.device),
        torch.tensor(1.0, device=y.device),
    )
    bce_loss = (bce * weight * mask).sum() / mask.sum().clamp_min(1.0)

    pair_mask = positive.unsqueeze(2) & negative.unsqueeze(1)
    if pair_mask.any():
        pair_matrix = F.softplus(
            -(scores.unsqueeze(2) - scores.unsqueeze(1))
        )
        pair_boost = torch.where(
            novel_positive.unsqueeze(2),
            cfg["novel_pair_boost"],
            1.0,
        )
        pair_loss = (
            pair_matrix * pair_mask.float() * pair_boost
        ).sum() / pair_mask.float().sum().clamp_min(1.0)
    else:
        pair_loss = torch.tensor(0.0, device=scores.device)

    has_positive = positive.any(dim=1)
    if has_positive.any():
        denominator = masked_logsumexp(
            scores, valid.float(), dim=1
        )
        numerator = masked_logsumexp(
            scores, positive.float(), dim=1
        )
        list_loss = (
            denominator[has_positive] - numerator[has_positive]
        ).mean()
    else:
        list_loss = torch.tensor(0.0, device=scores.device)

    has_novel_positive = novel_positive.any(dim=1)
    if has_novel_positive.any():
        denominator_novel = masked_logsumexp(
            scores, unseen.float(), dim=1
        )
        numerator_novel = masked_logsumexp(
            scores, novel_positive.float(), dim=1
        )
        novel_loss = (
            denominator_novel[has_novel_positive]
            - numerator_novel[has_novel_positive]
        ).mean()
    else:
        novel_loss = torch.tensor(0.0, device=scores.device)

    _, soft_ratio = soft_topk_novel_mass(
        scores,
        seen,
        mask,
        k=cfg["exposure_k"],
        tau=cfg["exposure_tau"],
    )
    exposure_target = novel_need_ratio.clamp(
        0.0, cfg["exposure_cap_ratio"]
    )
    exposure_prediction_loss = F.mse_loss(
        exposure_ratio_pred, exposure_target
    )
    under = F.relu(exposure_target - soft_ratio)
    over = F.relu(soft_ratio - exposure_target)
    exposure_mass_loss = (
        cfg["exposure_under_w"] * (under ** 2)
        * (1.0 + cfg["has_novel_boost"] * has_novel)
        + cfg["exposure_over_w"] * (over ** 2)
        * (1.0 + 0.5 * (1.0 - has_novel))
    ).mean()
    novel_presence_loss = (
        F.relu(cfg["min_novel_ratio_if_has"] - soft_ratio) ** 2
        * has_novel
    ).mean()

    total = (
        cfg["bce_w"] * bce_loss
        + cfg["pair_w"] * pair_loss
        + cfg["list_w"] * list_loss
        + cfg["novel_list_w"] * novel_loss
        + cfg["exposure_pred_w"] * exposure_prediction_loss
        + cfg["exposure_mass_w"] * exposure_mass_loss
        + cfg["novel_presence_w"] * novel_presence_loss
    )
    return total, {
        "bce": float(bce_loss.detach().cpu()),
        "pair": float(pair_loss.detach().cpu()),
        "list": float(list_loss.detach().cpu()),
        "novel": float(novel_loss.detach().cpu()),
        "exp_pred": float(exposure_prediction_loss.detach().cpu()),
        "exp_mass": float(exposure_mass_loss.detach().cpu()),
        "novel_presence": float(novel_presence_loss.detach().cpu()),
        "soft_ratio_mean": float(soft_ratio.detach().mean().cpu()),
    }

NewOnsetTeacher = ExposureAwareListwiseReranker
