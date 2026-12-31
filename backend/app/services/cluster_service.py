"""Spatial cluster analysis (Global & Local Moran's I) and neighbour similarity.

Fixed statistical parameters (do not tune post-hoc):
- Metric: x = ln(1 + mean(garbage_complaints over 3 months ending in target month))
- Weights: row-standardised queen contiguity
- Global Moran's I: permutation test with 999 permutations, fixed seed 42
- Local Moran's I (Anselin LISA): conditional permutation (hold ward fixed, shuffle
  the other N-1 wards) with 999 permutations, fixed seed 42, two-sided pseudo p < 0.05
- Cluster types: high-high, low-low, high-low, low-high, not significant
- Islands (0 neighbours) are excluded from the cluster test and reported separately.
"""
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

CLUSTER_NOTICE = (
    "Clusters of neighbouring wards with similar complaint counts. "
    "Counts reflect reporting as well as waste, and ward size and shape affect the result. "
    "Not confirmed blackspots."
)

CLUSTER_TYPES = ("high-high", "low-low", "high-low", "low-high", "not significant")
DEFAULT_PERMUTATIONS = 999
DEFAULT_SEED = 42
DEFAULT_ALPHA = 0.05


def build_queen_adjacency_from_polygons(
    polygons: Dict[int, Any],
    buffer_distance: float = 0.0,
) -> Dict[int, List[int]]:
    """Build symmetric queen-contiguity neighbour lists from Shapely geometries (no self-pairs)."""
    ward_ids = sorted(int(w) for w in polygons.keys())
    geoms = {
        int(w): (polygons[w].buffer(buffer_distance) if buffer_distance > 0 else polygons[w])
        for w in ward_ids
    }
    adj: Dict[int, List[int]] = {w: [] for w in ward_ids}
    for i, w1 in enumerate(ward_ids):
        g1 = geoms[w1]
        for w2 in ward_ids[i + 1 :]:
            if g1.intersects(geoms[w2]):
                adj[w1].append(w2)
                adj[w2].append(w1)
    for w in ward_ids:
        adj[w].sort()
    return adj


def summarize_adjacency(
    ward_rows: Iterable[Tuple[int, str]],
    adj_map: Dict[int, List[int]],
) -> Dict[str, Any]:
    """Compute adjacency summary metrics including islands and degree quantiles."""
    wards = sorted((int(wid), str(wname)) for wid, wname in ward_rows)
    degrees = [len(adj_map.get(wid, [])) for wid, _ in wards]
    islands = [
        {"ward_id": wid, "ward_name": wname}
        for wid, wname in wards
        if len(adj_map.get(wid, [])) == 0
    ]
    directed_pairs = sum(degrees)
    undirected_pairs = directed_pairs // 2
    return {
        "total_wards": len(wards),
        "directed_pairs": int(directed_pairs),
        "undirected_pairs": int(undirected_pairs),
        "islands_count": len(islands),
        "islands": islands,
        "min_neighbours": int(min(degrees)) if degrees else 0,
        "median_neighbours": float(np.median(degrees)) if degrees else 0.0,
        "max_neighbours": int(max(degrees)) if degrees else 0,
    }


def _row_standardised_weights(
    tested_ids: List[int],
    adj_map: Dict[int, List[int]],
) -> Tuple[csr_matrix, List[np.ndarray]]:
    """Build row-standardised sparse W matrix and neighbour index arrays."""
    idx_of = {wid: idx for idx, wid in enumerate(tested_ids)}
    n = len(tested_ids)
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    nbr_indices: List[np.ndarray] = []
    for i, wid in enumerate(tested_ids):
        nbrs = [idx_of[nb] for nb in adj_map.get(wid, []) if nb in idx_of and nb != wid]
        nbr_arr = np.array(nbrs, dtype=np.int64)
        nbr_indices.append(nbr_arr)
        if len(nbr_arr) > 0:
            w = 1.0 / float(len(nbr_arr))
            for j in nbr_arr:
                rows.append(i)
                cols.append(int(j))
                data.append(w)
    W = csr_matrix((data, (rows, cols)), shape=(n, n), dtype=float)
    return W, nbr_indices


def compute_spatial_clusters(
    ward_rows: List[Tuple[int, str]],
    adj_map: Dict[int, List[int]],
    df_monthly_3mo: pd.DataFrame,
    profile_wards: Optional[Dict[int, Dict[str, Any]]] = None,
    target_month_str: str = "",
    window_months: Optional[List[str]] = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """Compute Global and Local Moran's I spatial clusters and neighbour similarity."""
    sorted_wards = sorted((int(wid), str(wname)) for wid, wname in ward_rows)
    name_map = dict(sorted_wards)

    # Mean garbage_complaints per ward across the 3-month window
    mean_map: Dict[int, float] = {}
    if not df_monthly_3mo.empty:
        grouped = (
            df_monthly_3mo.groupby("ward_id", as_index=True)["garbage_complaints"]
            .mean()
            .to_dict()
        )
        mean_map = {int(k): float(v) for k, v in grouped.items()}

    # Identify islands (0 neighbours in adj_map) or wards missing data
    islands_excluded: List[Dict[str, Any]] = []
    candidate_ids: List[int] = []
    for wid, wname in sorted_wards:
        if len(adj_map.get(wid, [])) == 0:
            islands_excluded.append({"ward_id": wid, "ward_name": wname})
        elif wid in mean_map:
            candidate_ids.append(wid)

    # Filter adjacency to candidate_ids and drop any secondary island created by missing data
    cand_set = set(candidate_ids)
    tested_ids: List[int] = []
    for wid in candidate_ids:
        nbrs_in_cand = [nb for nb in adj_map.get(wid, []) if nb in cand_set and nb != wid]
        if len(nbrs_in_cand) == 0:
            islands_excluded.append({"ward_id": wid, "ward_name": name_map[wid]})
        else:
            tested_ids.append(wid)

    n_tested = len(tested_ids)
    expected_fp = round(alpha * n_tested, 2)
    note = (
        f"Pseudo p-values for {n_tested} tested wards are not corrected for multiple testing, "
        f"so about {expected_fp:.1f} wards ({alpha} x {n_tested}) would be significant by chance."
    )

    type_counts: Dict[str, int] = {ct: 0 for ct in CLUSTER_TYPES}

    if n_tested < 2:
        return {
            "month": target_month_str,
            "window_months": window_months or [],
            "global_morans_i": 0.0,
            "global_p_value": 1.0,
            "permutations": n_permutations,
            "seed": seed,
            "alpha": alpha,
            "wards_tested": n_tested,
            "expected_false_positives": expected_fp,
            "islands_excluded": islands_excluded,
            "type_counts": type_counts,
            "note": note,
            "notice": CLUSTER_NOTICE,
            "wards": [],
        }

    mean_vals = np.array([mean_map[wid] for wid in tested_ids], dtype=float)
    x = np.log1p(np.maximum(mean_vals, 0.0))
    z = x - np.mean(x)
    sum_z2 = float(np.sum(z ** 2))

    W, nbr_indices = _row_standardised_weights(tested_ids, adj_map)

    if sum_z2 <= 1e-12:
        global_i = 0.0
        global_p = 1.0
        local_i = np.zeros(n_tested, dtype=float)
        pseudo_ps = np.ones(n_tested, dtype=float)
        lag = np.zeros(n_tested, dtype=float)
    else:
        lag = W @ z
        m2 = sum_z2 / float(n_tested)
        global_i = float(np.sum(z * lag) / sum_z2)
        local_i = (z / m2) * lag

        # Global permutation test (999 random shuffles across wards, fixed seed)
        rng_global = np.random.default_rng(seed)
        if n_permutations > 0:
            z_perms = rng_global.permuted(
                np.broadcast_to(z[:, None], (n_tested, n_permutations)).copy(),
                axis=0,
            )
            w_z_perms = W @ z_perms
            global_perms = np.sum(z_perms * w_z_perms, axis=0) / sum_z2
            global_p = float((1 + np.sum(np.abs(global_perms) >= abs(global_i))) / (n_permutations + 1))
        else:
            global_p = 1.0

        # Local conditional permutation test (hold ward fixed, shuffle other N-1, fixed seed)
        rng_local = np.random.default_rng(seed)
        pseudo_ps = np.ones(n_tested, dtype=float)
        if n_permutations > 0:
            for i in range(n_tested):
                k_i = len(nbr_indices[i])
                other_z = np.delete(z, i)
                n_other = len(other_z)
                if k_i <= 0 or n_other == 0:
                    pseudo_ps[i] = 1.0
                    continue
                if k_i >= n_other:
                    lag_perm = np.full(n_permutations, float(np.mean(other_z)), dtype=float)
                else:
                    rand_scores = rng_local.random((n_permutations, n_other))
                    idx = np.argpartition(rand_scores, k_i - 1, axis=1)[:, :k_i]
                    lag_perm = other_z[idx].mean(axis=1)
                local_perm = (z[i] / m2) * lag_perm
                pseudo_ps[i] = float(
                    (1 + np.sum(np.abs(local_perm) >= abs(local_i[i]))) / (n_permutations + 1)
                )

    profile_map = profile_wards or {}
    wards_out: List[Dict[str, Any]] = []

    for i, wid in enumerate(tested_ids):
        p_val = float(pseudo_ps[i])
        zi = float(z[i])
        li_lag = float(lag[i])

        if p_val < alpha and zi != 0.0 and li_lag != 0.0:
            if zi > 0.0 and li_lag > 0.0:
                ctype = "high-high"
            elif zi < 0.0 and li_lag < 0.0:
                ctype = "low-low"
            elif zi > 0.0 and li_lag < 0.0:
                ctype = "high-low"
            else:
                ctype = "low-high"
        else:
            ctype = "not significant"

        type_counts[ctype] += 1

        nbr_wids = [nb for nb in adj_map.get(wid, []) if nb != wid]
        my_prof = profile_map.get(wid, {})
        my_cls = my_prof.get("chronic_class")
        my_pt = my_prof.get("problem_type")

        same_cls_count = 0
        same_pt_count = 0
        for nb in nbr_wids:
            nb_prof = profile_map.get(nb, {})
            if my_cls is not None and nb_prof.get("chronic_class") == my_cls:
                same_cls_count += 1
            if my_pt is not None and nb_prof.get("problem_type") == my_pt:
                same_pt_count += 1

        wards_out.append({
            "ward_id": wid,
            "ward_name": name_map[wid],
            "mean_3mo_complaints": round(float(mean_vals[i]), 3),
            "log_complaint_value": round(float(x[i]), 6),
            "local_i": round(float(local_i[i]), 6),
            "pseudo_p": round(p_val, 4),
            "cluster_type": ctype,
            "neighbour_count": len(nbr_wids),
            "same_chronic_class_neighbours": int(same_cls_count),
            "same_problem_type_neighbours": int(same_pt_count),
            "chronic_class": my_cls if my_cls is not None else my_prof.get("chronic_status"),
            "problem_type": my_pt,
        })

    return {
        "month": target_month_str,
        "window_months": window_months or [],
        "global_morans_i": round(global_i, 6),
        "global_p_value": round(global_p, 4),
        "permutations": n_permutations,
        "seed": seed,
        "alpha": alpha,
        "wards_tested": n_tested,
        "expected_false_positives": expected_fp,
        "islands_excluded": islands_excluded,
        "type_counts": type_counts,
        "note": note,
        "notice": CLUSTER_NOTICE,
        "wards": wards_out,
    }
