from __future__ import annotations

from typing import Mapping
import numpy as np

TOPK = 30

BASE_FEATURES = [
    "rank", "rank_norm", "inv_rank", "raw_score",
    "candidate_seen_in_history", "direct_candidate_path",
    "graph_evidence_score", "num_evidence_paths",
    "medication_relevance_score_raw", "lab_relevance_score_raw",
    "temporal_recency_score_raw", "hierarchy_support_score_raw",
    "candidate_related_drug_count", "candidate_related_lab_count",
    "score_v3", "score_new_branch", "score_v4_gate_final",
    "score_v4_gate", "score_v4_overall_branch", "score_v4_new_branch",
    "overall_score_v3", "overall_score_v3_raw", "overall_score_v4",
    "new_score_branch", "new_score_branch_raw",
    "new_score_branch_overall02", "new_score_branch_overall05",
    "new_score_evidence", "new_score_v4_branch",
    "group_seen_candidate_ratio", "group_unseen_candidate_ratio",
    "group_mean_graph_evidence", "group_max_new_score",
    "group_mean_new_score", "group_mean_overall_score",
    "group_pos_history_proxy",
    "ccs_pos_prior", "ccs_novel_pos_prior",
    "ccs_seen_pos_prior", "ccs_fp_prior",
    "q_pred_argmax", "q_pred_round_expected", "q_pred_expected",
]

def grouped_z(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64).reshape(-1, TOPK)
    mean = matrix.mean(axis=1, keepdims=True)
    # pandas GroupBy.std() in the original rerank_utils uses ddof=1.
    std = matrix.std(axis=1, ddof=1, keepdims=True)
    std[~np.isfinite(std) | (std == 0)] = 1.0
    return ((matrix - mean) / std).reshape(-1).astype(np.float32)

def build_candidate_features(
    ranks, raw, seen, direct, graph, num_paths, med, lab, temporal,
    hierarchy, drug_count, lab_count, current_scores: Mapping,
    priors: Mapping, q_values, *, new_onset_teacher=False,
):
    """Build features from caller-supplied arrays, ordered by complete candidate groups.

    No file access or stored training statistics. priors contains four per-candidate
    arrays; q_values contains three auxiliary predictions per candidate group.
    The teacher placeholder occupies its original position before the prior features.
    """
    names = ("ranks", "raw", "seen", "direct", "graph", "num_paths", "med", "lab",
             "temporal", "hierarchy", "drug_count", "lab_count")
    arrays = [np.asarray(v, dtype=np.float32).reshape(-1) for v in
              (ranks, raw, seen, direct, graph, num_paths, med, lab, temporal,
               hierarchy, drug_count, lab_count)]
    ranks, raw, seen, direct, graph, num_paths, med, lab, temporal, hierarchy, drug_count, lab_count = arrays
    n = len(raw)
    if not n or n % TOPK or any(len(v) != n for v in arrays):
        raise ValueError("Expected complete groups of 30 candidates.")
    if not np.array_equal(ranks.reshape(-1, TOPK), np.broadcast_to(np.arange(1, TOPK + 1), (n // TOPK, TOPK))):
        raise ValueError("Expected initial candidate order.")
    current_scores = {k: np.asarray(v, dtype=np.float32).reshape(-1) for k, v in current_scores.items()}
    priors = {k: np.asarray(v, dtype=np.float32).reshape(-1) for k, v in priors.items()}
    if any(len(v) != n for v in (*current_scores.values(), *priors.values())):
        raise ValueError("Candidate arrays must be aligned.")
    q_values = np.asarray(q_values, dtype=np.float32)
    if q_values.shape != (n // TOPK, 3):
        raise ValueError("Expected three auxiliary values per candidate group.")
    q_repeated = np.repeat(q_values, TOPK, axis=0)
    z_raw = grouped_z(raw)
    z_v3 = grouped_z(current_scores["score_v3"])
    z_new = grouped_z(current_scores["score_new_branch"])
    z_v4_overall = grouped_z(current_scores["score_v4_overall_branch"])
    z_v4_new = grouped_z(current_scores["score_v4_new_branch"])
    z_med = grouped_z(med)
    z_lab = grouped_z(lab)
    z_temporal = grouped_z(temporal)
    z_hierarchy = grouped_z(hierarchy)
    z_drug = grouped_z(drug_count)
    z_lab_count = grouped_z(lab_count)

    overall_score_v3 = z_v3
    overall_score_v3_raw = z_v3 + 0.2 * z_raw
    overall_score_v4 = z_v4_overall + 0.2 * z_v3
    new_score_branch = z_new
    new_score_branch_raw = z_new + 0.2 * z_raw
    new_score_branch_overall02 = z_new + 0.2 * z_v3
    new_score_branch_overall05 = z_new + 0.5 * z_v3
    new_score_evidence = (
        z_new + 0.20 * z_med + 0.20 * z_lab
        + 0.10 * z_temporal + 0.10 * z_hierarchy
        + 0.10 * z_drug + 0.10 * z_lab_count
    )
    new_score_v4_branch = z_v4_new + 0.3 * z_new

    seen_matrix = seen.reshape(-1, TOPK).astype(np.float32)
    graph_matrix = graph.reshape(-1, TOPK)
    new_matrix = new_score_branch.reshape(-1, TOPK)
    overall_matrix = overall_score_v3.reshape(-1, TOPK)
    group_seen_ratio = seen_matrix.mean(axis=1)
    group_unseen_ratio = 1.0 - group_seen_ratio
    group_mean_graph = graph_matrix.mean(axis=1)
    group_max_new = new_matrix.max(axis=1)
    group_mean_new = new_matrix.mean(axis=1)
    group_mean_overall = overall_matrix.mean(axis=1)
    seen_count = seen_matrix.sum(axis=1)
    group_pos_proxy = (
        (overall_matrix * seen_matrix).sum(axis=1)
        / np.maximum(seen_count, 1.0)
    )
    repeated = lambda values: np.repeat(
        np.asarray(values, dtype=np.float32), TOPK
    )
    matrix = np.column_stack([
        ranks.astype(np.float32),
        (ranks.astype(np.float32) - 1.0) / 29.0,
        1.0 / np.maximum(ranks.astype(np.float32), 1.0),
        raw, seen.astype(np.float32), direct, graph, num_paths,
        med, lab, temporal, hierarchy, drug_count, lab_count,
        current_scores["score_v3"],
        current_scores["score_new_branch"],
        current_scores["score_v4_gate_final"],
        current_scores["score_v4_gate"],
        current_scores["score_v4_overall_branch"],
        current_scores["score_v4_new_branch"],
        overall_score_v3, overall_score_v3_raw, overall_score_v4,
        new_score_branch, new_score_branch_raw,
        new_score_branch_overall02, new_score_branch_overall05,
        new_score_evidence, new_score_v4_branch,
        repeated(group_seen_ratio), repeated(group_unseen_ratio),
        repeated(group_mean_graph), repeated(group_max_new),
        repeated(group_mean_new), repeated(group_mean_overall),
        repeated(group_pos_proxy),
        priors["ccs_pos_prior"], priors["ccs_novel_pos_prior"],
        priors["ccs_seen_pos_prior"], priors["ccs_fp_prior"],
        q_repeated[:, 0], q_repeated[:, 1], q_repeated[:, 2],
    ]).astype(np.float32, copy=False)
    if new_onset_teacher:
        matrix = np.insert(matrix, 36, 0.0, axis=1)
    if matrix.shape[1] != (44 if new_onset_teacher else 43) or not np.isfinite(matrix).all():
        raise ValueError("Invalid candidate features.")
    return matrix


def standardize_features(features, mean, std):
    """Apply caller-supplied normalization parameters; none are embedded here."""
    return ((np.asarray(features, dtype=np.float32) - mean) / std).astype(np.float32)
