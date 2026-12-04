from __future__ import annotations

import math
from collections import Counter
from typing import Mapping
import numpy as np

def history_state(graph_seen: int, source_seen: int) -> int:
    if graph_seen and source_seen:
        return 1
    if graph_seen and not source_seen:
        return 2
    if not graph_seen and source_seen:
        return 3
    return 0

def direct_path_allowed(
    graph_seen: int,
    source_seen: int,
    policy: str,
) -> int:
    if policy == "intersection":
        return int(bool(graph_seen and source_seen))
    if policy == "source":
        return int(bool(source_seen))
    raise ValueError(f"Unsupported direct-path policy={policy}")

def candidate_evidence(
    history_keys, matched_history_keys, graph_seen, source_seen,
    medication_by_visit: Mapping, lab_by_visit: Mapping,
    diagnosis_count, icd_count, hierarchy_present, history_visit_count=None,
):
    """Compute numeric evidence from caller-provided historical records.

    Medication rows are (name, count); lab rows are (item, name, category, count).
    Only historical matching visits are used. No identifiers or record text are
    returned or written. The caller must exclude the target visit from history.
    """
    history = list(dict.fromkeys(history_keys))
    matched = set(matched_history_keys)
    if not matched.issubset(set(history)):
        raise ValueError("Matching visits must belong to history.")
    source = [key for key in history if key in matched]
    if bool(source) != bool(source_seen):
        raise ValueError("Historical evidence status mismatch.")
    eligible = direct_path_allowed(graph_seen, source_seen, "intersection")
    candidate = source if eligible else []
    direct = int(bool(candidate))
    drug_counter = Counter()
    lab_counter = Counter()
    drug_pairs = lab_pairs = 0
    for key in candidate:
        for drug, count in medication_by_visit.get(key, ()):
            if not drug:
                continue
            drug_counter[drug] += max(int(count), 1)
            drug_pairs += 1
        for item, name, _category, count in lab_by_visit.get(key, ()):
            item = item or name
            if not item:
                continue
            lab_counter[item] += max(int(count), 1)
            lab_pairs += 1
    length = max(len(history), history_visit_count or 0, 1)
    positions = [history.index(key) + 1 for key in candidate]
    temporal = max(positions) / length if positions else 0.0
    effective_diag = max(int(diagnosis_count), 0) if direct else 0
    hierarchy_present = int(bool(hierarchy_present))
    raw = np.asarray([
        math.log1p(effective_diag) + 0.5 * math.log1p(len(candidate)),
        math.log1p(sum(drug_counter.values())),
        math.log1p(sum(lab_counter.values())),
        temporal,
        float(hierarchy_present) + 0.1 * math.log1p(icd_count),
        len(candidate) / length if candidate else 0.0,
    ], dtype=np.float32)
    return {
        "history_state": history_state(graph_seen, source_seen),
        "direct_candidate_path": direct,
        "raw_evidence_scores": raw,
        "candidate_related_drug_count": drug_pairs,
        "candidate_related_lab_count": lab_pairs,
        "num_evidence_paths": len(candidate) + drug_pairs + lab_pairs + hierarchy_present,
    }


def composite_evidence(raw_scores):
    """Normalize the six evidence components across one candidate set."""
    raw = np.asarray(raw_scores, dtype=np.float32).astype(np.float64)
    if raw.ndim != 2 or raw.shape[1] != 6 or raw.shape[0] == 0:
        raise ValueError("Expected a nonempty candidate-by-six matrix.")
    low, high = raw.min(axis=0), raw.max(axis=0)
    norm = np.divide(raw - low, high - low, out=np.zeros_like(raw), where=high > low).astype(np.float32)
    weights = (0.35, 0.20, 0.20, 0.10, 0.05, 0.10)
    score = sum(w * norm[:, j] for j, w in enumerate(weights)).astype(np.float32)
    return score, norm
