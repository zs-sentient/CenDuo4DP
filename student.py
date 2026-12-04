from __future__ import annotations

from typing import Any, Mapping, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class DualBranch(nn.Module):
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
            enable_nested_tensor=False,
        )

        def head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

        self.overall = head()
        self.novel = head()
        self.gate = head()
        self.exposure = head()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.input(x)
        padding = mask <= 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding)

        overall = self.overall(hidden).squeeze(-1)
        novel = self.novel(hidden).squeeze(-1)
        gate = torch.sigmoid(self.gate(hidden).squeeze(-1))
        final = gate * overall + (1.0 - gate) * novel

        overall = overall.masked_fill(padding, -1e9)
        novel = novel.masked_fill(padding, -1e9)
        final = final.masked_fill(padding, -1e9)

        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denominator
        exposure_ratio = torch.sigmoid(
            self.exposure(pooled).squeeze(-1)
        )
        return {
            "final": final,
            "overall": overall,
            "novel": novel,
            "gate": gate,
            "exp_ratio": exposure_ratio,
        }

def masked_logsumexp(
    score: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return torch.logsumexp(
        score.masked_fill(mask <= 0, -1e9), dim=1
    )

def list_loss(
    score: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    has_positive = positive.any(dim=1)
    if not has_positive.any():
        return torch.tensor(0.0, device=score.device)
    return (
        masked_logsumexp(score, valid.float())[has_positive]
        - masked_logsumexp(score, positive.float())[has_positive]
    ).mean()

def pair_loss(
    score: torch.Tensor,
    y: torch.Tensor,
    seen: torch.Tensor,
    mask: torch.Tensor,
    novel_boost: float = 1.0,
) -> torch.Tensor:
    valid = mask > 0
    positive = (y > 0.5) & valid
    negative = (y <= 0.5) & valid
    novel_positive = positive & (seen <= 0.5)
    pair_mask = positive.unsqueeze(2) & negative.unsqueeze(1)
    if not pair_mask.any():
        return torch.tensor(0.0, device=score.device)
    loss = F.softplus(-(score.unsqueeze(2) - score.unsqueeze(1)))
    boost = torch.where(
        novel_positive.unsqueeze(2),
        torch.tensor(novel_boost, device=score.device),
        torch.tensor(1.0, device=score.device),
    )
    return (
        loss * pair_mask.float() * boost
    ).sum() / pair_mask.float().sum().clamp_min(1.0)

def weighted_bce(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(
        score.masked_fill(mask <= 0, 0.0),
        target,
        reduction="none",
    )
    return (loss * weight * mask).sum() / mask.sum().clamp_min(1.0)

def soft_novel_ratio(
    score: torch.Tensor,
    seen: torch.Tensor,
    mask: torch.Tensor,
    k: int = 10,
    tau: float = 0.35,
) -> torch.Tensor:
    probabilities = torch.softmax(
        score.masked_fill(mask <= 0, -1e9) / tau,
        dim=1,
    )
    unseen = (seen <= 0.5).float() * mask
    return k * (probabilities * unseen).sum(dim=1) / float(k)

def distill_mse(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return (
        ((student - teacher) ** 2) * mask
    ).sum() / mask.sum().clamp_min(1.0)

def distill_kl(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    student_scaled = student.masked_fill(mask <= 0, -1e9) / temperature
    teacher_scaled = teacher.masked_fill(mask <= 0, -1e9) / temperature
    return F.kl_div(
        F.log_softmax(student_scaled, dim=1),
        F.softmax(teacher_scaled, dim=1),
        reduction="batchmean",
    ) * (temperature ** 2)

def masked_group_zscore(
    score: torch.Tensor,
    mask: torch.Tensor,
    clamp: float = 4.0,
) -> torch.Tensor:
    m = mask.float()
    count = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (
        score.masked_fill(mask <= 0, 0.0) * m
    ).sum(dim=1, keepdim=True) / count
    variance = (((score - mean) * m) ** 2).sum(
        dim=1, keepdim=True
    ) / count
    std = torch.sqrt(variance + 1e-6)
    zscore = torch.clamp((score - mean) / std, -clamp, clamp)
    return zscore.masked_fill(mask <= 0, -1e9)

def calibrated_fusion(
    outputs: Mapping[str, torch.Tensor],
    mask: torch.Tensor,
    branch_scale: float = 1.0,
    gate_temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    overall_calibrated = masked_group_zscore(
        outputs["overall"], mask, clamp=4.0
    )
    novel_calibrated = masked_group_zscore(
        outputs["novel"], mask, clamp=4.0
    )
    gate = outputs["gate"].clamp(1e-6, 1.0 - 1e-6)
    if gate_temperature != 1.0:
        gate_logit = torch.log(gate / (1.0 - gate))
        gate = torch.sigmoid(gate_logit / gate_temperature)
    final = branch_scale * (
        gate * overall_calibrated
        + (1.0 - gate) * novel_calibrated
    )
    final = final.masked_fill(mask <= 0, -1e9)
    return final, overall_calibrated, novel_calibrated, gate

def compute_loss(
    outputs: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    seen: torch.Tensor,
    mask: torch.Tensor,
    novel_need_ratio: torch.Tensor,
    has_novel: torch.Tensor,
    teacher: torch.Tensor,
    cfg: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = mask > 0
    unseen = (seen <= 0.5) & valid
    seen_mask = (seen > 0.5) & valid
    positive = (y > 0.5) & valid
    negative = (y <= 0.5) & valid
    novel_positive = positive & unseen
    seen_positive = positive & seen_mask

    overall = outputs["overall"]
    novel = outputs["novel"]
    final, overall_cal, novel_cal, gate = calibrated_fusion(
        outputs,
        mask,
        branch_scale=cfg.get("branch_scale", 1.0),
        gate_temperature=cfg.get("gate_temperature", 1.0),
    )
    exposure = outputs["exp_ratio"]
    overall_teacher = teacher[:, :, 0]
    novel_teacher = teacher[:, :, 1]

    final_weight = (
        torch.ones_like(y)
        + positive.float() * (cfg["pos_weight"] - 1.0)
    )
    final_weight = final_weight * torch.where(
        novel_positive,
        torch.tensor(cfg["novel_pos_boost"], device=y.device),
        torch.tensor(1.0, device=y.device),
    )
    final_weight = final_weight * torch.where(
        unseen & negative,
        torch.tensor(cfg["novel_neg_weight"], device=y.device),
        torch.tensor(1.0, device=y.device),
    )
    final_bce = weighted_bce(final, y, mask, final_weight)
    final_pair = pair_loss(
        final, y, seen, mask, cfg["novel_pair_boost"]
    )
    final_list = list_loss(final, positive, valid)
    final_novel = list_loss(final, novel_positive, unseen)

    overall_weight = (
        torch.ones_like(y)
        + positive.float() * (cfg["overall_pos_weight"] - 1.0)
    )
    overall_weight = overall_weight * torch.where(
        seen_positive,
        torch.tensor(cfg["seen_pos_boost"], device=y.device),
        torch.tensor(1.0, device=y.device),
    )
    overall_label = (
        weighted_bce(overall_cal, y, mask, overall_weight)
        + cfg["overall_pair_w"]
        * pair_loss(overall_cal, y, seen, mask, 1.0)
        + cfg["overall_list_w"]
        * list_loss(overall_cal, positive, valid)
    )
    overall_distill = (
        distill_mse(overall, overall_teacher, mask)
        + cfg["teacher_kl_w"]
        * distill_kl(
            overall,
            overall_teacher,
            mask,
            cfg["teacher_temp"],
        )
    )

    novel_target = novel_positive.float()
    novel_mask = unseen.float()
    if novel_mask.sum() > 0:
        novel_weight = (
            torch.ones_like(y)
            + novel_target
            * (cfg["novel_branch_pos_weight"] - 1.0)
        )
        novel_label = (
            weighted_bce(
                novel_cal, novel_target, novel_mask, novel_weight
            )
            + cfg["novel_branch_list_w"]
            * list_loss(novel_cal, novel_positive, unseen)
        )
        novel_distill = (
            distill_mse(novel, novel_teacher, novel_mask)
            + cfg["teacher_kl_w"]
            * distill_kl(
                novel,
                novel_teacher,
                novel_mask,
                cfg["teacher_temp"],
            )
        )
    else:
        novel_label = torch.tensor(0.0, device=y.device)
        novel_distill = torch.tensor(0.0, device=y.device)

    soft_ratio = soft_novel_ratio(
        final,
        seen,
        mask,
        cfg["exposure_k"],
        cfg["exposure_tau"],
    )
    exposure_target = novel_need_ratio.clamp(
        0.0, cfg["exposure_cap_ratio"]
    )
    exposure_prediction_loss = F.mse_loss(
        exposure, exposure_target
    )
    under = F.relu(exposure_target - soft_ratio)
    over = F.relu(soft_ratio - exposure_target)
    exposure_mass_loss = (
        cfg["exposure_under_w"]
        * (under ** 2)
        * (1.0 + cfg["has_novel_boost"] * has_novel)
        + cfg["exposure_over_w"]
        * (over ** 2)
        * (1.0 + 0.5 * (1.0 - has_novel))
    ).mean()

    gate_target = torch.where(
        unseen, torch.zeros_like(y), torch.ones_like(y)
    )
    gate_weight = (
        seen_positive.float() * cfg["gate_seen_pos_w"]
        + novel_positive.float() * cfg["gate_novel_pos_w"]
        + (negative & valid).float() * cfg["gate_neg_w"]
    )
    if gate_weight.sum() > 0:
        gate_loss = (
            F.binary_cross_entropy(
                gate.clamp(1e-6, 1.0 - 1e-6),
                gate_target,
                reduction="none",
            )
            * gate_weight
            * mask
        ).sum() / gate_weight.sum().clamp_min(1.0)
    else:
        gate_loss = torch.tensor(0.0, device=y.device)
    average_gate = (gate * mask).sum() / mask.sum().clamp_min(1.0)
    gate_prior = (average_gate - cfg["gate_prior_mean"]) ** 2

    total = (
        cfg["final_bce_w"] * final_bce
        + cfg["final_pair_w"] * final_pair
        + cfg["final_list_w"] * final_list
        + cfg["final_novel_list_w"] * final_novel
        + cfg["overall_branch_w"] * overall_label
        + cfg["novel_branch_w"] * novel_label
        + cfg["overall_distill_w"] * overall_distill
        + cfg["novel_distill_w"] * novel_distill
        + cfg["exposure_pred_w"] * exposure_prediction_loss
        + cfg["exposure_mass_w"] * exposure_mass_loss
        + cfg["gate_loss_w"] * gate_loss
        + cfg["gate_prior_w"] * gate_prior
    )
    parts = {
        "final_bce": final_bce,
        "final_pair": final_pair,
        "final_list": final_list,
        "final_novel": final_novel,
        "overall_label": overall_label,
        "overall_distill": overall_distill,
        "novel_label": novel_label,
        "novel_distill": novel_distill,
        "exp_pred": exposure_prediction_loss,
        "exp_mass": exposure_mass_loss,
        "gate_loss": gate_loss,
        "gate_prior": gate_prior,
        "avg_gate": average_gate,
        "soft_novel_ratio": soft_ratio.mean(),
    }
    return total, {
        key: float(value.detach().cpu())
        for key, value in parts.items()
    }

CenDuo4DP = DualBranch
