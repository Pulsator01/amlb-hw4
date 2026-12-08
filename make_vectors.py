#!/usr/bin/env python3
"""Build the 16-dimensional stock and manager vectors for HW4.

Run from this directory:

    python3 make_vectors.py
    python3 make_vectors.py --eval

The default command writes stocks.csv and managers.csv. ``--eval`` writes the
same files and prints the H1 2025 -> H2 2025 and Q1-Q3 2025 -> Q4 2025
backtests. Inputs are ``data/`` and ``external.parquet`` only.

The bank scores a pair by cosine. Fourteen coordinates hold a shared
content factorization. Two coordinates place each manager on an IPO-propensity
circle and give each cold listing a fixed participation weight.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from itertools import combinations
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.stats import rankdata

# Apple's Accelerate BLAS warns on valid products that contain zeros.
warnings.filterwarnings("ignore", message="divide by zero encountered in matmul", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="overflow encountered in matmul", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in matmul", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EXTERNAL_PATH = ROOT / "external.parquet"
STOCKS_PATH = Path.cwd() / "stocks.csv"
MANAGERS_PATH = Path.cwd() / "managers.csv"
METRICS_PATH = Path("/tmp/hw4_sec_cache/validation_metrics.json")

SEED = 42
EMBEDDING_DIM = 16
PERP_DIM = 14
NEAR_ZERO = 1e-8
PROP_LIMIT = 0.995
TARGET_STD = 0.35
SMOOTH_LAMBDA = 0.70
IPO_UPWEIGHT = 3.0
KNN_K = 5
KNN_TAU = 0.1
# Packed Test 2 rises on both backtests and Test 1 stays within 0.001.
KNN_WEIGHT = 0.15
TAU_SHRINK = 5.0
WARM_LOSS_WEIGHT = 1.0
COLD_LOSS_WEIGHT = 0.30
# Gamma leaves the 14 content coordinates 1-gamma^2 = 0.5775 of each squared norm.
# Alpha is smaller when the only propensity signal is the non-mega-cap share.
GAMMA = 0.65
ALPHA_NO_IPO = 0.55
ALPHA_WITH_IPO = 0.80
# Observed IPO participation outranks the non-mega-cap share when a prior IPO book exists.
IPO_LOG_WEIGHT = 2.0
IPO_GRAPH_WEIGHT = 1.5
SHARE_WEIGHT = 1.0
SHARE_GRAPH_WEIGHT = 1.0
# "current" uses the base quarter only. "decay" uses stack_decay of value_usd.
CONTENT_VALUES = "current"
# Q2 13Fs are public for the H1->H2 decision once the ordinary filing wave has closed.
H1_FILING_CUTOFF = "2025-08-18"
# Q3 13Fs: 30 Sep + 45 days is 14 Nov 2025 (a Friday). 17 Nov admits the same filings.
Q3_FILING_CUTOFF = "2025-11-17"
# Q3->Q4 Test 3 peaks here; the gain is in the least-popular quartile.
WARM_IPO_ALPHA = 0.5
SVD_RANK = 16
EASE_LAMBDA_LOOSE = 20.0
EASE_LAMBDA_TIGHT = 100.0
ALS_RANK = 16
ALS_ALPHA = 40.0
ALS_REG = 10.0
ALS_ITERS = 12
ALTERNATING_ITERS = 150
ALTERNATING_TOL = 1e-8
LBFGS_MAXITER = 80
HOLDER_FLOOR = 1
MIN_POSITIVE_HOLDERS = 3
MIN_GROUP_CANDIDATES = 3
N_POPULARITY_GROUPS = 4
TIE_EPSILON = 1e-12
SIC4_MATCH = 1.0
SIC3_MATCH = 0.6
SIC2_MATCH = 0.3

Q1_END = "2025-03-31"
Q2_END = "2025-06-30"
Q3_END = "2025-09-30"
Q4_END = "2025-12-31"
FINAL_CUTOFF = "2026-03-02"
HIST_ESTABLISHED_CUTOFF = "2025-06-30"
QUARTERS = (Q1_END, Q2_END, Q3_END, Q4_END)
DECAY_LAG_WEIGHTS = (1.0, 0.65, 0.40, 0.25)

N_STOCKS = 197
N_MANAGERS = 200
STOCK_IDS = [f"S{index:03d}" for index in range(1, N_STOCKS + 1)]
MANAGER_IDS = [f"M{index:03d}" for index in range(1, N_MANAGERS + 1)]

# Relative weights from the warm-library comparison: SVD, loose EASE, and
# implicit ALS carry the collaborative signal; the rest regularize it.
COMPONENT_WEIGHTS = (
    ("svd", 1.0),
    ("ease20", 1.0),
    ("ease100", 0.5),
    ("ials", 1.0),
    ("graph", 0.5),
    ("sic", 0.5),
    ("dropped", 0.5),
    ("quartile", 0.25),
)
WARM_IPO_ALPHA_GRID = (0.0, 0.3, 0.5, 0.9)
MODEL_KEYS = (
    "e5-large-v2",
    "bge-base-en-v1.5",
    "all-mpnet-base-v2",
    "gte-base",
    "all-MiniLM-L6-v2",
    "finbert",
)
VECTOR_HEADER = ["stock_id"] + [f"d{index}" for index in range(1, EMBEDDING_DIM + 1)]
MANAGER_HEADER = ["manager_id"] + [f"d{index}" for index in range(1, EMBEDDING_DIM + 1)]


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    out = np.array(matrix, dtype=float, copy=True)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    bad = norms.ravel() < NEAR_ZERO
    out /= np.maximum(norms, NEAR_ZERO)
    if np.any(bad):
        out[bad] = 0.0
        out[bad, 0] = 1.0
    return out


def repair_rows(matrix: np.ndarray) -> np.ndarray:
    out = np.array(matrix, dtype=float, copy=True)
    norms = np.linalg.norm(out, axis=1)
    bad = norms < NEAR_ZERO
    if not np.any(bad):
        return out
    good = out[~bad]
    prior = good.mean(axis=0) if good.size else np.zeros(out.shape[1])
    if float(np.linalg.norm(prior)) < NEAR_ZERO:
        prior = np.zeros(out.shape[1])
        prior[0] = 1.0
    out[bad] = prior
    return out


def zscore(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    scale = float(array.std())
    if scale < NEAR_ZERO:
        return np.zeros_like(array)
    return (array - float(array.mean())) / scale


def col_z(matrix: np.ndarray) -> np.ndarray:
    center = matrix.mean(axis=0, keepdims=True)
    scale = matrix.std(axis=0, keepdims=True)
    scale = np.where(scale < NEAR_ZERO, 1.0, scale)
    return (matrix - center) / scale


def standardize_columns(matrix: np.ndarray, std: float) -> np.ndarray:
    return std * col_z(matrix)


def standardize_rows(matrix: np.ndarray, reference: np.ndarray, apply_mask: np.ndarray, std: float) -> np.ndarray:
    """Per-manager z-score. Mean and scale come from ``reference`` columns."""
    out = np.zeros_like(matrix, dtype=float)
    for row in range(matrix.shape[0]):
        ref = np.flatnonzero(reference[row])
        if ref.size < 2:
            continue
        center = float(matrix[row, ref].mean())
        scale = float(matrix[row, ref].std())
        if scale < NEAR_ZERO:
            continue
        columns = np.flatnonzero(apply_mask[row])
        out[row, columns] = std * (matrix[row, columns] - center) / scale
    return out


def sic_digits(value: object) -> str:
    text = "" if value is None else str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    digits = "".join(character for character in text if character.isdigit())
    return digits.zfill(4) if digits else ""


def one_hot(labels: list[str]) -> np.ndarray:
    keys = sorted(set(labels))
    index = {key: position for position, key in enumerate(keys)}
    matrix = np.zeros((len(labels), len(keys)), dtype=float)
    for row, label in enumerate(labels):
        matrix[row, index[label]] = 1.0
    return matrix


def sic_feature_matrix(sic_codes: list[str], owners: list[str]) -> np.ndarray:
    blocks = [
        one_hot([code[:2] for code in sic_codes]),
        one_hot([code[:3] for code in sic_codes]),
        one_hot(sic_codes),
        one_hot(owners),
    ]
    return np.hstack(blocks)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    if not np.isfinite(s).all() or not np.isfinite(y).all():
        return float("nan")
    n_pos = int((y == 1.0).sum())
    n_neg = int((y == 0.0).sum())
    if n_pos == 0 or n_neg == 0 or n_pos + n_neg != y.size:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1.0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pairwise_match_score(diff: np.ndarray) -> float:
    scores = np.full(diff.shape, 0.5, dtype=float)
    scores[diff > TIE_EPSILON] = 1.0
    scores[diff < -TIE_EPSILON] = 0.0
    return float(scores.mean())


def mean_test1(scores: np.ndarray, labels: np.ndarray) -> float:
    aucs = [roc_auc(labels[:, column], scores[:, column]) for column in range(labels.shape[1])]
    return float(np.mean(aucs))


def mean_test2(scores: np.ndarray, holder_idx: list[np.ndarray], pairs: list[tuple[int, int]]) -> float:
    pair_scores = []
    for left, right in pairs:
        only_left = np.setdiff1d(holder_idx[left], holder_idx[right], assume_unique=False)
        only_right = np.setdiff1d(holder_idx[right], holder_idx[left], assume_unique=False)
        if only_left.size == 0 or only_right.size == 0:
            continue
        diff = (
            scores[only_left, left][:, None]
            + scores[only_right, right][None, :]
            - scores[only_left, right][:, None]
            - scores[only_right, left][None, :]
        )
        pair_scores.append(pairwise_match_score(diff))
    if not pair_scores:
        return float("nan")
    return float(np.mean(pair_scores))


def cosine_matrix(managers: np.ndarray, stocks: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        dots = managers @ stocks.T
    denom = np.outer(np.linalg.norm(managers, axis=1), np.linalg.norm(stocks, axis=1))
    scores = np.full(dots.shape, np.nan, dtype=float)
    np.divide(dots, denom, out=scores, where=denom > 0)
    return scores


class History:
    """Holdings and the listing calendar used by the three historical tests."""

    def __init__(self, data_dir: Path):
        self.companies = pd.read_csv(data_dir / "companies.csv", dtype=str)
        self.companies["listing_date"] = self.companies["listing_date"].fillna("").str[:10]
        self.holdings = pd.read_csv(data_dir / "holdings.csv", dtype={"quarter_end": str, "manager_id": str, "stock_id": str})
        self.holdings["value_usd"] = pd.to_numeric(self.holdings["value_usd"])
        self.filings = pd.read_csv(data_dir / "filings.csv", dtype=str)
        self.status = dict(zip(self.companies["stock_id"], self.companies["status"]))
        self.listing = dict(zip(self.companies["stock_id"], self.companies["listing_date"]))
        self.ticker = dict(zip(self.companies["stock_id"], self.companies["ticker"]))
        self._holders: dict[str, dict[str, set[str]]] = {}
        self._filers = {
            quarter: set(group["manager_id"])
            for quarter, group in self.filings.groupby("quarter_end")
        }

    def filers(self, quarter: str) -> set[str]:
        return self._filers[quarter]

    def holders(self, quarter: str) -> dict[str, set[str]]:
        cached = self._holders.get(quarter)
        if cached is not None:
            return cached
        rows = self.holdings[(self.holdings["quarter_end"] == quarter) & (self.holdings["value_usd"] > 0)]
        grouped: dict[str, set[str]] = {}
        for stock_id, manager_id in zip(rows["stock_id"], rows["manager_id"]):
            grouped.setdefault(stock_id, set()).add(manager_id)
        self._holders[quarter] = grouped
        return grouped

    def stocks_trading_at(self, quarter: str) -> list[str]:
        selected = []
        for row in self.companies.itertuples(index=False):
            if row.status == "established":
                selected.append(row.stock_id)
            elif row.status == "ipo_2025H2" and row.listing_date and row.listing_date <= quarter:
                selected.append(row.stock_id)
        return selected

    def test1_records(self) -> list[dict]:
        records = []
        ipo = self.companies[self.companies["status"] == "ipo_2025H2"]
        for row in ipo.itertuples(index=False):
            quarter = Q3_END if row.listing_date <= Q3_END else Q4_END
            filers = self.filers(quarter)
            held = self.holders(quarter).get(row.stock_id, set()) & filers
            records.append(
                {
                    "stock_id": row.stock_id,
                    "ticker": row.ticker,
                    "listing_date": row.listing_date,
                    "eval_quarter": quarter,
                    "n_holders": len(held),
                    "holders": held,
                    "filers": filers,
                }
            )
        records.sort(key=lambda record: record["stock_id"])
        return records


def listings_for(records: list[dict], eval_quarter: str | None) -> list[dict]:
    chosen = []
    for record in records:
        if record["n_holders"] < MIN_POSITIVE_HOLDERS:
            continue
        if eval_quarter is not None and record["eval_quarter"] != eval_quarter:
            continue
        chosen.append(record)
    return chosen


def score_listings(scores: np.ndarray, manager_ids: list[str], records: list[dict]) -> dict:
    labels = []
    holder_idx = []
    for record in records:
        if set(manager_ids) != record["filers"]:
            raise RuntimeError(f"filer set changed for {record['stock_id']}")
        outcome = np.array([1 if manager_id in record["holders"] else 0 for manager_id in manager_ids], dtype=int)
        labels.append(outcome)
        holder_idx.append(np.flatnonzero(outcome == 1))
    label_matrix = np.column_stack(labels)
    pairs = list(combinations(range(len(records)), 2))
    return {
        "test1": mean_test1(scores, label_matrix),
        "test2": mean_test2(scores, holder_idx, pairs),
        "n_stocks": len(records),
        "n_pairs": len(pairs),
    }


def group_by_qcut(stock_ids: list[str], popularity: dict[str, int]) -> list[list[str]]:
    values = np.array([popularity[stock_id] for stock_id in stock_ids], dtype=float)
    binned = pd.qcut(values, N_POPULARITY_GROUPS, duplicates="drop")
    groups = []
    for interval in binned.categories:
        groups.append([stock_id for stock_id, label in zip(stock_ids, binned) if label == interval])
    return groups


def test3_partition(history: History, base_quarter: str, target_quarter: str) -> dict:
    candidates = history.stocks_trading_at(base_quarter)
    filers = history.filers(target_quarter)
    base = history.holders(base_quarter)
    target = history.holders(target_quarter)
    eligible = []
    for stock_id in candidates:
        newcomers = (target.get(stock_id, set()) & filers) - base.get(stock_id, set())
        if len(newcomers) >= MIN_POSITIVE_HOLDERS:
            eligible.append(stock_id)
    eligible = sorted(eligible)
    popularity = {stock_id: len(base.get(stock_id, set())) for stock_id in eligible}
    return {
        "manager_ids": sorted(filers),
        "eligible": eligible,
        "groups": group_by_qcut(eligible, popularity),
        "base_holders": base,
        "target_holders": target,
        "popularity": popularity,
    }


def score_test3(history: History, manager_ids: list[str], warm_ids: list[str], matrix: np.ndarray, base: str, target: str) -> dict:
    partition = test3_partition(history, base, target)
    if partition["manager_ids"] != manager_ids:
        raise RuntimeError("Test 3 manager axis does not match the factor matrix")
    column_of = {stock_id: index for index, stock_id in enumerate(warm_ids)}
    missing = [stock_id for stock_id in partition["eligible"] if stock_id not in column_of]
    if missing:
        raise RuntimeError(f"Test 3 stock missing from the warm table: {missing[:5]}")
    group_means = []
    manager_means = []
    for row, manager_id in enumerate(manager_ids):
        group_aucs = []
        for group in partition["groups"]:
            candidates = [
                stock_id
                for stock_id in group
                if manager_id not in partition["base_holders"].get(stock_id, set())
            ]
            if len(candidates) < MIN_GROUP_CANDIDATES:
                continue
            labels = np.array(
                [
                    1 if manager_id in partition["target_holders"].get(stock_id, set()) else 0
                    for stock_id in candidates
                ],
                dtype=int,
            )
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            columns = [column_of[stock_id] for stock_id in candidates]
            auc = roc_auc(labels, matrix[row, columns])
            if np.isfinite(auc):
                group_aucs.append(auc)
        if group_aucs:
            manager_means.append(float(np.mean(group_aucs)))
    for group in partition["groups"]:
        aucs = []
        for row, manager_id in enumerate(manager_ids):
            candidates = [
                stock_id
                for stock_id in group
                if manager_id not in partition["base_holders"].get(stock_id, set())
            ]
            if len(candidates) < MIN_GROUP_CANDIDATES:
                continue
            labels = np.array(
                [
                    1 if manager_id in partition["target_holders"].get(stock_id, set()) else 0
                    for stock_id in candidates
                ],
                dtype=int,
            )
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            columns = [column_of[stock_id] for stock_id in candidates]
            auc = roc_auc(labels, matrix[row, columns])
            if np.isfinite(auc):
                aucs.append(auc)
        group_means.append(float(np.mean(aucs)) if aucs else float("nan"))
    return {
        "test3": float(np.mean(manager_means)) if manager_means else float("nan"),
        "groups": group_means,
        "n_eligible": len(partition["eligible"]),
        "n_managers": len(manager_means),
        "popularity_min": [min(partition["popularity"][stock_id] for stock_id in group) for group in partition["groups"]],
        "popularity_max": [max(partition["popularity"][stock_id] for stock_id in group) for group in partition["groups"]],
        "group_sizes": [len(group) for group in partition["groups"]],
    }


def pivot_values(holdings: pd.DataFrame, quarter: str, manager_ids: list[str], stock_ids: list[str]) -> np.ndarray:
    rows = holdings[(holdings["quarter_end"] == quarter) & (holdings["stock_id"].isin(stock_ids)) & (holdings["value_usd"] > 0)]
    if rows.empty:
        return np.zeros((len(manager_ids), len(stock_ids)), dtype=float)
    grouped = rows.groupby(["manager_id", "stock_id"], as_index=False)["value_usd"].sum()
    frame = grouped.pivot(index="manager_id", columns="stock_id", values="value_usd")
    frame = frame.reindex(index=manager_ids, columns=stock_ids).fillna(0.0)
    return frame.to_numpy(dtype=float)


def decay_weights(base_quarter: str) -> dict[str, float]:
    anchor = QUARTERS.index(base_quarter)
    weights = {}
    for lag, weight in enumerate(DECAY_LAG_WEIGHTS):
        quarter_index = anchor - lag
        if quarter_index < 0:
            break
        weights[QUARTERS[quarter_index]] = weight
    return weights


def stack_decay(panels: dict[str, np.ndarray], base_quarter: str) -> np.ndarray:
    total = np.zeros_like(next(iter(panels.values())), dtype=float)
    for quarter, weight in decay_weights(base_quarter).items():
        total = total + weight * panels[quarter]
    return total


def ease_steck(matrix: np.ndarray, reg: float) -> np.ndarray:
    gram = matrix.T @ matrix
    precision = np.linalg.solve(gram + reg * np.eye(gram.shape[0]), np.eye(gram.shape[0]))
    diagonal = np.diag(precision).copy()
    diagonal[np.abs(diagonal) < NEAR_ZERO] = NEAR_ZERO
    weights = -precision / diagonal[np.newaxis, :]
    np.fill_diagonal(weights, 0.0)
    return matrix @ weights


def svd_reconstruction(matrix: np.ndarray, rank: int) -> np.ndarray:
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    width = min(rank, singular.size)
    return (left[:, :width] * singular[:width]) @ right[:width]


def als_update(fixed: np.ndarray, confidence: np.ndarray, preference: np.ndarray, reg: float, eye: np.ndarray) -> np.ndarray:
    base = fixed.T @ fixed
    updated = np.zeros((preference.shape[0], fixed.shape[1]), dtype=float)
    for row in range(preference.shape[0]):
        extra = confidence[row]
        gram = base + fixed.T @ (extra[:, None] * fixed) + reg * eye
        target = (1.0 + extra) * preference[row]
        updated[row] = np.linalg.solve(gram, fixed.T @ target)
    return updated


def implicit_als(matrix: np.ndarray, rank: int, alpha: float, reg: float, n_iter: int, seed: int) -> np.ndarray:
    preference = (matrix > 0).astype(float)
    confidence = alpha * matrix
    generator = np.random.default_rng(seed)
    users = generator.normal(scale=0.01, size=(matrix.shape[0], rank))
    items = generator.normal(scale=0.01, size=(matrix.shape[1], rank))
    eye = np.eye(rank)
    for _ in range(n_iter):
        items = als_update(users, confidence.T, preference.T, reg, eye)
        users = als_update(items, confidence, preference, reg, eye)
    return users @ items.T


def graded_sic_scores(holdings_matrix: np.ndarray, codes: list[str]) -> np.ndarray:
    count = len(codes)
    kernel = np.zeros((count, count), dtype=float)
    for left in range(count):
        left_code = codes[left]
        if not left_code:
            continue
        for right in range(count):
            if left == right:
                continue
            right_code = codes[right]
            if not right_code:
                continue
            if left_code == right_code:
                kernel[left, right] = SIC4_MATCH
            elif left_code[:3] == right_code[:3]:
                kernel[left, right] = SIC3_MATCH
            elif left_code[:2] == right_code[:2]:
                kernel[left, right] = SIC2_MATCH
    return holdings_matrix @ kernel


def within_quartile_vector(anchor: np.ndarray, parts: list[np.ndarray]) -> np.ndarray:
    combined = np.zeros(anchor.shape[0], dtype=float)
    try:
        binned = pd.qcut(anchor, N_POPULARITY_GROUPS, duplicates="drop")
    except ValueError:
        return np.sum([zscore(part) for part in parts], axis=0)
    labels = np.asarray(binned)
    for interval in binned.categories:
        mask = labels == interval
        if int(mask.sum()) < 2:
            continue
        for part in parts:
            combined[mask] += zscore(part[mask])
    return combined


def tfidf_weights(values: np.ndarray, ipo_columns: np.ndarray, upweight: float) -> np.ndarray:
    popularity = np.maximum((values > 0).sum(axis=0), 1).astype(float)
    idf = np.log((1.0 + values.shape[0]) / (1.0 + popularity))
    weights = np.log1p(values) * idf
    if upweight != 1.0 and np.any(ipo_columns):
        weights = weights.copy()
        weights[:, ipo_columns] *= upweight
    return weights


def weighted_profiles(stock_vectors: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denom = weights.sum(axis=1, keepdims=True)
    numer = weights @ stock_vectors
    profiles = np.zeros_like(numer)
    np.divide(numer, denom, out=profiles, where=denom > 0)
    return profiles, denom.ravel() <= 0


def smooth_profiles(profiles: np.ndarray, empty: np.ndarray, graph: np.ndarray, lam: float) -> np.ndarray:
    source = profiles.copy()
    source[empty] = 0.0
    mixed = (1.0 - lam) * source + lam * (graph @ source)
    return repair_rows(mixed)


def query_affinity(
    vectors: np.ndarray,
    holding_values: np.ndarray,
    graph: np.ndarray,
    ipo_columns: np.ndarray,
    query_index: np.ndarray,
    upweight: float,
) -> np.ndarray:
    """Column-standardized cosine of smoothed holding centroids to query rows."""
    n_profile = holding_values.shape[1]
    centered = repair_rows(vectors - vectors[:n_profile].mean(axis=0))
    weights = tfidf_weights(holding_values, ipo_columns, upweight)
    profiles, empty = weighted_profiles(centered[:n_profile], weights)
    smoothed = smooth_profiles(profiles, empty, graph, SMOOTH_LAMBDA)
    affinity = np.nan_to_num(cosine_matrix(smoothed, centered[query_index]), nan=0.0)
    return col_z(affinity)


def knn_transfer(similarity: np.ndarray, source: np.ndarray, k: int, tau: float) -> np.ndarray:
    k = min(k, similarity.shape[1])
    chosen = np.argpartition(similarity, -k, axis=1)[:, -k:]
    chosen_sim = np.take_along_axis(similarity, chosen, axis=1)
    order = np.argsort(-chosen_sim, axis=1)
    chosen = np.take_along_axis(chosen, order, axis=1)
    chosen_sim = np.take_along_axis(similarity, chosen, axis=1)
    shifted = chosen_sim - chosen_sim.max(axis=1, keepdims=True)
    weights = np.exp(shifted / tau)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), NEAR_ZERO)
    gathered = source[:, chosen.ravel()].reshape(source.shape[0], similarity.shape[0], k)
    return np.einsum("mck,ck->mc", gathered, weights)


def blended_embedding(single: np.ndarray, chunked: np.ndarray) -> np.ndarray:
    return unit_rows(0.5 * unit_rows(single) + 0.5 * unit_rows(chunked))


def left_basis(matrix: np.ndarray, rank: int) -> np.ndarray:
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    width = min(rank, singular.size, left.shape[1])
    basis = np.zeros((matrix.shape[0], rank), dtype=float)
    basis[:, :width] = left[:, :width]
    return basis


def _sphere_from_spectrum(evals: np.ndarray, evecs: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    scale = float(np.linalg.norm(coeff))
    active = np.abs(coeff) > 1e-8 * (scale + 1.0)
    if not np.any(active):
        return evecs[:, 0].copy()
    pole = float(evals[np.flatnonzero(active)[0]])
    hi = pole - 1e-8

    def norm_sq(lam: float) -> float:
        gap = evals - lam
        return float(np.sum((coeff * coeff) / (gap * gap)))

    if norm_sq(hi) < 1.0:
        kernel = np.abs(evals - pole) <= 1e-7
        particular = np.zeros_like(coeff)
        particular[~kernel] = coeff[~kernel] / (evals[~kernel] - pole)
        vector = evecs @ particular
        missing = 1.0 - float(vector @ vector)
        vector = vector + np.sqrt(max(missing, 0.0)) * evecs[:, 0]
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > NEAR_ZERO else evecs[:, 0].copy()
    lo = hi - 1.0
    for _ in range(60):
        if norm_sq(lo) <= 1.0:
            break
        lo = hi - 2.0 * (hi - lo)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if norm_sq(mid) > 1.0:
            hi = mid
        else:
            lo = mid
    lam = 0.5 * (lo + hi)
    vector = evecs @ (coeff / (evals - lam))
    norm = float(np.linalg.norm(vector))
    if norm <= NEAR_ZERO:
        return evecs[:, 0].copy()
    return vector / norm


def spherical_least_squares(gram: np.ndarray, linear: np.ndarray) -> np.ndarray:
    gram = 0.5 * (gram + gram.T)
    evals, evecs = np.linalg.eigh(gram)
    return _sphere_from_spectrum(evals, evecs, evecs.T @ linear)


def spherical_least_squares_batch(gram: np.ndarray, linear: np.ndarray) -> np.ndarray:
    gram = 0.5 * (gram + gram.T)
    evals, evecs = np.linalg.eigh(gram)
    coeff = evecs.T @ linear
    rows = np.zeros((linear.shape[1], linear.shape[0]), dtype=float)
    for index in range(linear.shape[1]):
        rows[index] = _sphere_from_spectrum(evals, evecs, coeff[:, index])
    return rows


def project_columns(users: np.ndarray, target: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    items = np.zeros((target.shape[1], users.shape[1]), dtype=float)
    if mask is None:
        return spherical_least_squares_batch(users.T @ users, users.T @ target)
    for column in range(target.shape[1]):
        rows = mask[:, column] > 0
        design = users[rows]
        if design.shape[0] == 0:
            items[column, 0] = 1.0
            continue
        items[column] = spherical_least_squares(design.T @ design, design.T @ target[rows, column])
    return items


def project_users(warm_items, cold_items, warm_target, cold_target, warm_mask, warm_weight, cold_weight) -> np.ndarray:
    cold_gram = cold_weight * (cold_items.T @ cold_items)
    cold_linear = cold_weight * (cold_items.T @ cold_target.T)
    users = np.zeros((warm_target.shape[0], warm_items.shape[1]), dtype=float)
    for row in range(warm_target.shape[0]):
        chosen = warm_mask[row] > 0
        design = warm_items[chosen]
        gram = cold_gram + warm_weight * (design.T @ design)
        linear = cold_linear[:, row] + warm_weight * (design.T @ warm_target[row, chosen])
        users[row] = spherical_least_squares(gram, linear)
    return users


def frobenius_loss(users, warm_items, cold_items, warm_target, cold_target, warm_mask, warm_weight, cold_weight) -> float:
    warm_residual = warm_mask * (users @ warm_items.T - warm_target)
    cold_residual = users @ cold_items.T - cold_target
    return float(warm_weight * np.sum(warm_residual * warm_residual) + cold_weight * np.sum(cold_residual * cold_residual))


def alternating_unit_ridge(warm_target, cold_target, warm_mask, cold_weight) -> dict:
    warm_weight = WARM_LOSS_WEIGHT
    joint = np.concatenate(
        [np.sqrt(cold_weight) * cold_target, np.sqrt(warm_weight) * warm_target * warm_mask],
        axis=1,
    )
    users = unit_rows(left_basis(joint, PERP_DIM))
    warm_items = project_columns(users, warm_target, warm_mask)
    cold_items = project_columns(users, cold_target, None)
    start = frobenius_loss(users, warm_items, cold_items, warm_target, cold_target, warm_mask, warm_weight, cold_weight)
    last = start
    used = 0
    for step in range(ALTERNATING_ITERS):
        users = project_users(warm_items, cold_items, warm_target, cold_target, warm_mask, warm_weight, cold_weight)
        warm_items = project_columns(users, warm_target, warm_mask)
        cold_items = project_columns(users, cold_target, None)
        used = step + 1
        loss = frobenius_loss(users, warm_items, cold_items, warm_target, cold_target, warm_mask, warm_weight, cold_weight)
        if abs(last - loss) <= ALTERNATING_TOL * max(1.0, abs(last)):
            last = loss
            break
        last = loss
    return {"users": users, "warm_items": warm_items, "cold_items": cold_items, "loss_start": start, "loss_end": last, "iterations": used}


def _unit_backward(unit: np.ndarray, norms: np.ndarray, grad_unit: np.ndarray) -> np.ndarray:
    projected = grad_unit - unit * np.sum(unit * grad_unit, axis=1, keepdims=True)
    return projected / norms


def lbfgs_unit_ridge(warm_target, cold_target, warm_mask, cold_weight, users0, warm0, cold0) -> dict:
    warm_weight = WARM_LOSS_WEIGHT
    n_managers, rank = users0.shape
    n_warm = warm0.shape[0]
    n_cold = cold0.shape[0]
    start = np.concatenate([users0.ravel(), warm0.ravel(), cold0.ravel()])

    def split(flat: np.ndarray):
        cursor = 0
        users = flat[cursor : cursor + n_managers * rank].reshape(n_managers, rank)
        cursor += n_managers * rank
        warm = flat[cursor : cursor + n_warm * rank].reshape(n_warm, rank)
        cursor += n_warm * rank
        cold = flat[cursor:].reshape(n_cold, rank)
        return users, warm, cold

    def objective(flat: np.ndarray):
        raw_users, raw_warm, raw_cold = split(flat)
        user_norm = np.maximum(np.linalg.norm(raw_users, axis=1, keepdims=True), NEAR_ZERO)
        warm_norm = np.maximum(np.linalg.norm(raw_warm, axis=1, keepdims=True), NEAR_ZERO)
        cold_norm = np.maximum(np.linalg.norm(raw_cold, axis=1, keepdims=True), NEAR_ZERO)
        users = raw_users / user_norm
        warm = raw_warm / warm_norm
        cold = raw_cold / cold_norm
        warm_residual = warm_mask * (users @ warm.T - warm_target)
        cold_residual = users @ cold.T - cold_target
        loss = warm_weight * np.sum(warm_residual * warm_residual) + cold_weight * np.sum(cold_residual * cold_residual)
        grad_users = 2.0 * warm_weight * (warm_residual @ warm) + 2.0 * cold_weight * (cold_residual @ cold)
        grad_warm = 2.0 * warm_weight * (warm_residual.T @ users)
        grad_cold = 2.0 * cold_weight * (cold_residual.T @ users)
        grad = np.concatenate(
            [
                _unit_backward(users, user_norm, grad_users).ravel(),
                _unit_backward(warm, warm_norm, grad_warm).ravel(),
                _unit_backward(cold, cold_norm, grad_cold).ravel(),
            ]
        )
        return float(loss), grad

    result = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": LBFGS_MAXITER, "ftol": 1e-12, "maxfun": 4000},
    )
    raw_users, raw_warm, raw_cold = split(result.x)
    return {
        "users": unit_rows(raw_users),
        "warm_items": unit_rows(raw_warm),
        "cold_items": unit_rows(raw_cold),
        "loss_end": float(result.fun),
        "iterations": int(result.nit),
        "success": bool(result.success),
        "message": str(result.message),
    }


def fit_joint(warm_target: np.ndarray, cold_target: np.ndarray, warm_mask: np.ndarray) -> dict:
    alternating = alternating_unit_ridge(warm_target, cold_target, warm_mask, COLD_LOSS_WEIGHT)
    polished = lbfgs_unit_ridge(
        warm_target,
        cold_target,
        warm_mask,
        COLD_LOSS_WEIGHT,
        alternating["users"],
        alternating["warm_items"],
        alternating["cold_items"],
    )
    if polished["loss_end"] <= alternating["loss_end"] + 1e-9:
        chosen = polished
        chosen["solver"] = "lbfgs"
        chosen["alternating_iterations"] = alternating["iterations"]
        chosen["loss_start"] = alternating["loss_start"]
    else:
        chosen = alternating
        chosen["solver"] = "alternating"
        chosen["alternating_iterations"] = alternating["iterations"]
    return chosen


def pack_circle(propensity: np.ndarray, u_perp: np.ndarray, v_perp: np.ndarray, alpha: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    propensity = np.clip(np.asarray(propensity, dtype=float), -PROP_LIMIT, PROP_LIMIT)
    alpha = np.asarray(alpha, dtype=float)
    if np.any((alpha < 0.0) | (alpha >= 1.0)):
        raise ValueError("stock participation must lie in [0, 1)")
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must lie in (0, 1)")
    content_scale = np.sqrt(1.0 - gamma * gamma)
    manager_scale = np.sqrt(np.maximum(0.0, 1.0 - propensity * propensity))
    stock_scale = np.sqrt(np.maximum(0.0, 1.0 - alpha * alpha))
    managers = np.concatenate(
        [(gamma * propensity)[:, None], (gamma * manager_scale)[:, None], content_scale * u_perp],
        axis=1,
    )
    stocks = np.concatenate([alpha[:, None], np.zeros((v_perp.shape[0], 1)), stock_scale[:, None] * v_perp], axis=1)
    return managers, stocks


def lists_to_matrix(values) -> np.ndarray:
    return np.vstack([np.asarray(row, dtype=np.float64) for row in values])


def load_external() -> dict:
    table = pq.read_table(EXTERNAL_PATH)
    frame = table.to_pandas()
    if frame["entity_id"].tolist() != STOCK_IDS + MANAGER_IDS:
        raise RuntimeError("external.parquet is not stocks S001..S197 followed by managers M001..M200")
    stocks = frame.iloc[:N_STOCKS].set_index("entity_id")
    managers = frame.iloc[N_STOCKS:].set_index("entity_id")
    embeddings = {}
    for model in MODEL_KEYS:
        for period in ("hist", "final"):
            for kind in ("single", "chunked"):
                column = f"{model}_{period}_{kind}"
                embeddings[(model, period, kind)] = lists_to_matrix(stocks[column])
    graphs = {
        "q2": lists_to_matrix(managers["s13f_q2"]),
        "q4": lists_to_matrix(managers["s13f_q4"]),
    }
    for name, graph in graphs.items():
        if graph.shape != (N_MANAGERS, N_MANAGERS):
            raise RuntimeError(f"{name} similarity is {graph.shape}")
        if float(np.max(np.abs(np.diag(graph)))) > 1e-5:
            raise RuntimeError(f"{name} similarity diagonal is not zero")
        if not np.allclose(graph.sum(axis=1), 1.0, atol=1e-4):
            raise RuntimeError(f"{name} similarity rows are not normalized")
    metadata = {key.decode(): value.decode() for key, value in (table.schema.metadata or {}).items()}
    return {"stocks": stocks, "managers": managers, "embeddings": embeddings, "graphs": graphs, "metadata": metadata}


def audit_cutoffs(stocks: pd.DataFrame, managers: pd.DataFrame, companies: pd.DataFrame) -> list[str]:
    status = dict(zip(companies["stock_id"], companies["status"]))
    listing = dict(zip(companies["stock_id"], companies["listing_date"].fillna("").astype(str).str[:10]))
    problems = []
    for stock_id in STOCK_IDS:
        row = stocks.loc[stock_id]
        hist = str(row["hist_filing_date"])[:10]
        final = str(row["final_filing_date"])[:10]
        kind = status[stock_id]
        if not hist or not final:
            problems.append(f"{stock_id} missing a filing date")
            continue
        if kind == "established":
            if hist > HIST_ESTABLISHED_CUTOFF:
                problems.append(f"{stock_id} hist filing {hist} is after {HIST_ESTABLISHED_CUTOFF}")
            if final > FINAL_CUTOFF:
                problems.append(f"{stock_id} final filing {final} is after {FINAL_CUTOFF}")
        else:
            ipo_listing = listing[stock_id]
            if not ipo_listing or hist >= ipo_listing or final >= ipo_listing:
                problems.append(f"{stock_id} filing hist={hist} final={final} is not strictly before {ipo_listing}")
    for manager_id in MANAGER_IDS:
        row = managers.loc[manager_id]
        q2_date = str(row["q2_filing_date"])[:10]
        q4_date = str(row["q4_filing_date"])[:10]
        if q2_date < Q2_END or q2_date > FINAL_CUTOFF:
            problems.append(f"{manager_id} Q2 filing {q2_date} breaks the cutoff")
        if q4_date < Q4_END or q4_date > FINAL_CUTOFF:
            problems.append(f"{manager_id} Q4 filing {q4_date} breaks the cutoff")
    return problems


def representation_bank(bundle: dict, period: str, stock_ids: list[str]) -> list[tuple[str, np.ndarray]]:
    row_of = {stock_id: index for index, stock_id in enumerate(STOCK_IDS)}
    rows = [row_of[stock_id] for stock_id in stock_ids]
    sic = [sic_digits(bundle["stocks"].loc[stock_id, "sic"]) for stock_id in stock_ids]
    owners = [str(bundle["stocks"].loc[stock_id, "owner_org"]) for stock_id in stock_ids]
    members = []
    for model in MODEL_KEYS:
        single = bundle["embeddings"][(model, period, "single")][rows]
        chunked = bundle["embeddings"][(model, period, "chunked")][rows]
        members.append((model, blended_embedding(single, chunked)))
    members.append(("sic", sic_feature_matrix(sic, owners)))
    return members


def propensity_vector(parts: list[np.ndarray]) -> np.ndarray:
    composite = np.sum([zscore(part) for part in parts], axis=0)
    return np.clip(np.tanh(zscore(composite)), -PROP_LIMIT, PROP_LIMIT)


def build_propensity(
    values_established: np.ndarray,
    total_positions: np.ndarray,
    graph: np.ndarray,
    ipo_count: np.ndarray,
    missing_totals: np.ndarray,
) -> np.ndarray:
    """Map book shape, and observed IPO participation when it exists, onto (-1, 1)."""
    totals = np.asarray(total_positions, dtype=float)
    missing = np.asarray(missing_totals, dtype=bool) | ~np.isfinite(totals)
    safe_totals = np.maximum(np.where(np.isfinite(totals), totals, 1.0), 1.0)
    share = 1.0 - np.clip(np.asarray(values_established, dtype=float) / safe_totals, 0.0, 1.0)
    if np.any(missing):
        observed = share[~missing]
        fill = float(observed.mean()) if observed.size else 0.0
        share = share.copy()
        share[missing] = fill
    if float(np.std(ipo_count)) > NEAR_ZERO:
        logged = np.log1p(np.asarray(ipo_count, dtype=float))
        composite = (
            IPO_LOG_WEIGHT * zscore(logged)
            + IPO_GRAPH_WEIGHT * zscore(graph @ logged)
            + SHARE_WEIGHT * zscore(share)
            + SHARE_GRAPH_WEIGHT * zscore(graph @ share)
        )
        return np.clip(np.tanh(zscore(composite)), -PROP_LIMIT, PROP_LIMIT)
    return propensity_vector([share, graph @ share])


def slice_public_holdings(holdings: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Keep holdings whose own filing_date was public on the simulated decision date."""
    if "filing_date" not in holdings.columns:
        raise RuntimeError("holdings have no filing_date")
    public = holdings.loc[holdings["filing_date"] <= cutoff].copy()
    if public.empty:
        raise RuntimeError(f"no holdings on or before {cutoff}")
    latest = str(public["filing_date"].max())
    if latest > cutoff:
        raise RuntimeError(f"filing_date {latest} passed the {cutoff} cutoff")
    print(f"holdings filing_date<={cutoff}: rows={len(public)} latest={latest}", flush=True)
    return public.drop(columns=["filing_date"])


def managers_filed_by(history: History, quarter: str, cutoff: str) -> set[str]:
    filings = history.filings
    chosen = filings[(filings["quarter_end"] == quarter) & (filings["filing_date"] <= cutoff)]
    return set(chosen["manager_id"])


def established_position_counts(
    history: History,
    value_panels: dict[str, np.ndarray],
    warm_ids: list[str],
    established_ids: list[str],
    base_quarter: str,
    cutoff: str,
) -> np.ndarray:
    """Established names held in the latest quarter that was public by ``cutoff``.

    A manager who filed the base quarter on time keeps that quarter, including a
    genuine zero. A manager whose base-quarter filing was still private falls
    back to the latest earlier quarter that was already public.
    """
    column = {stock_id: index for index, stock_id in enumerate(warm_ids)}
    established_index = [column[stock_id] for stock_id in established_ids]
    counts = np.zeros(len(MANAGER_IDS), dtype=float)
    unresolved = np.ones(len(MANAGER_IDS), dtype=bool)
    anchor = QUARTERS.index(base_quarter)
    for quarter_index in range(anchor, -1, -1):
        quarter = QUARTERS[quarter_index]
        filed = managers_filed_by(history, quarter, cutoff)
        take = np.array(
            [bool(unresolved[index] and MANAGER_IDS[index] in filed) for index in range(len(MANAGER_IDS))],
            dtype=bool,
        )
        if np.any(take):
            panel = value_panels[quarter]
            counts[take] = (panel[take][:, established_index] > 0).sum(axis=1)
        unresolved[take] = False
        if not np.any(unresolved):
            break
    return counts


def content_holding_values(value_panels: dict[str, np.ndarray], current_values: np.ndarray, spec: dict) -> np.ndarray:
    mode = spec.get("content_values", CONTENT_VALUES)
    if mode == "current":
        return current_values
    if mode == "decay":
        return stack_decay(value_panels, spec["base_quarter"])
    raise ValueError(f"unknown content value mode {mode}")


def prepare_window(bundle: dict, history: History, holdings: pd.DataFrame, spec: dict) -> dict:
    manager_ids = MANAGER_IDS
    warm_ids = spec["warm_ids"]
    cold_ids = spec["cold_ids"]
    universe = warm_ids + cold_ids
    n_warm = len(warm_ids)
    members = representation_bank(bundle, spec["text_period"], universe)
    public_holdings = slice_public_holdings(holdings, spec["filing_cutoff"])
    value_panels = {quarter: pivot_values(public_holdings, quarter, manager_ids, warm_ids) for quarter in QUARTERS}
    binary_panels = {quarter: (values > 0).astype(float) for quarter, values in value_panels.items()}
    current_values = value_panels[spec["base_quarter"]]
    content_values = content_holding_values(value_panels, current_values, spec)
    current_binary = binary_panels[spec["base_quarter"]]
    decay = stack_decay(binary_panels, spec["base_quarter"])
    earlier = np.zeros_like(current_binary)
    for quarter in decay_weights(spec["base_quarter"]):
        if quarter != spec["base_quarter"]:
            earlier = np.maximum(earlier, binary_panels[quarter])
    dropped = earlier * (1.0 - current_binary)
    holders = current_binary.sum(axis=0)
    previous_quarter = QUARTERS[QUARTERS.index(spec["base_quarter"]) - 1]
    previous_binary = binary_panels[previous_quarter]
    additions = ((current_binary > 0) & (previous_binary <= 0)).sum(axis=0)
    previous_holders = previous_binary.sum(axis=0)
    add_rate = additions / np.maximum(previous_holders, 1.0)
    quartile = within_quartile_vector(holders, [holders, add_rate])
    codes = [sic_digits(bundle["stocks"].loc[stock_id, "sic"]) for stock_id in warm_ids]
    graph = bundle["graphs"][spec["graph_key"]]
    components = {
        "svd": svd_reconstruction(decay, SVD_RANK),
        "ease20": ease_steck(decay, EASE_LAMBDA_LOOSE),
        "ease100": ease_steck(decay, EASE_LAMBDA_TIGHT),
        "ials": implicit_als(decay, ALS_RANK, ALS_ALPHA, ALS_REG, ALS_ITERS, SEED),
        "graph": graph @ decay,
        "sic": graded_sic_scores(decay, codes),
        "dropped": dropped,
        "quartile": np.repeat(quartile[None, :], len(manager_ids), axis=0),
    }
    held = current_binary > 0
    unheld = ~held
    reference = unheld & (holders[None, :] >= HOLDER_FLOOR)
    standardized = {
        name: standardize_rows(matrix, reference, unheld, 1.0)
        for name, matrix in components.items()
    }
    blend = np.zeros_like(decay)
    for name, weight in COMPONENT_WEIGHTS:
        blend = blend + weight * standardized[name]
    ipo_mask = np.array([history.status[stock_id] == "ipo_2025H2" for stock_id in warm_ids])
    query_all = np.arange(n_warm, n_warm + len(cold_ids))
    member_cold = {}
    cold_blocks = []
    for name, vectors in members:
        affinity = query_affinity(vectors, content_values, graph, ipo_mask, query_all, IPO_UPWEIGHT)
        member_cold[name] = affinity
        cold_blocks.append(affinity)
    centroid = np.mean(cold_blocks, axis=0)
    warm_content = np.zeros((len(manager_ids), n_warm), dtype=float)
    ipo_positions = np.flatnonzero(ipo_mask)
    if ipo_positions.size:
        content_blocks = []
        for _name, vectors in members:
            content_blocks.append(
                query_affinity(vectors[:n_warm], content_values, graph, ipo_mask, ipo_positions, IPO_UPWEIGHT)
            )
        warm_content[:, ipo_positions] = np.mean(content_blocks, axis=0)
    sim_blocks = []
    for _name, vectors in members:
        warm_unit = unit_rows(vectors[:n_warm])
        cold_unit = unit_rows(vectors[n_warm:])
        sim_blocks.append(cold_unit @ warm_unit.T)
    similarity = np.mean(sim_blocks, axis=0)
    transferred = col_z(knn_transfer(similarity, decay, KNN_K, KNN_TAU))
    established_ids = [stock_id for stock_id in warm_ids if history.status[stock_id] == "established"]
    established_positions = established_position_counts(
        history,
        value_panels,
        warm_ids,
        established_ids,
        spec["base_quarter"],
        spec["filing_cutoff"],
    )
    if np.any(ipo_mask):
        ipo_count = (decay[:, ipo_mask] > 0).sum(axis=1).astype(float)
    else:
        ipo_count = np.zeros(len(manager_ids))
    totals = pd.to_numeric(
        bundle["managers"].loc[manager_ids, spec["position_column"]],
        errors="coerce",
    ).to_numpy(dtype=float)
    unavailable = set()
    if spec["position_column"] == "q2_total_positions":
        unavailable = set(json.loads(bundle["metadata"].get("q2_positions_unavailable", "[]")))
    missing_totals = np.array([manager_id in unavailable for manager_id in manager_ids], dtype=bool)
    propensity = build_propensity(established_positions, totals, graph, ipo_count, missing_totals)
    w_cf = holders / (holders + TAU_SHRINK)
    return {
        "spec": spec,
        "warm_ids": warm_ids,
        "cold_ids": cold_ids,
        "held": held,
        "unheld": unheld,
        "reference": reference,
        "holders": holders,
        "blend": blend,
        "standardized": standardized,
        "centroid": centroid,
        "transferred": transferred,
        "member_cold": member_cold,
        "warm_content": warm_content,
        "ipo_mask": ipo_mask,
        "w_cf": w_cf,
        "propensity": propensity,
        "ipo_count": ipo_count,
    }


def cold_matrix(prepared: dict, knn_weight: float) -> np.ndarray:
    return (1.0 - knn_weight) * prepared["centroid"] + knn_weight * prepared["transferred"]


def shrink_blend(prepared: dict) -> np.ndarray:
    blend = prepared["blend"].copy()
    for column in np.flatnonzero(prepared["ipo_mask"]):
        weight = float(prepared["w_cf"][column])
        rows = prepared["unheld"][:, column]
        blend[rows, column] = weight * blend[rows, column] + (1.0 - weight) * prepared["warm_content"][rows, column]
    return blend


def factorize(prepared: dict, knn_weight: float) -> dict:
    blend = shrink_blend(prepared)
    warm_target = standardize_rows(blend, prepared["reference"], prepared["unheld"], TARGET_STD)
    cold_target = standardize_columns(cold_matrix(prepared, knn_weight), TARGET_STD)
    warm_mask = prepared["unheld"].astype(float)
    fit = fit_joint(warm_target, cold_target, warm_mask)
    fit["knn_weight"] = knn_weight
    fit["warm_ids"] = prepared["warm_ids"]
    fit["cold_ids"] = prepared["cold_ids"]
    fit["ipo_mask"] = prepared["ipo_mask"]
    fit["w_cf"] = prepared["w_cf"]
    fit["propensity"] = prepared["propensity"]
    fit["ipo_count"] = prepared["ipo_count"]
    return fit


def participation_alpha(ipo_count: np.ndarray) -> float:
    """Cold-listing weight. Observed IPO participation can carry a heavier coordinate."""
    if float(np.std(ipo_count)) <= NEAR_ZERO:
        return ALPHA_NO_IPO
    return ALPHA_WITH_IPO


def pack_fit(fit: dict, warm_ipo_alpha: float, alpha: float | None = None, gamma: float | None = None) -> dict:
    circle_alpha = participation_alpha(fit["ipo_count"]) if alpha is None else float(alpha)
    circle_gamma = GAMMA if gamma is None else float(gamma)
    alpha_warm = np.zeros(len(fit["warm_ids"]), dtype=float)
    alpha_warm[fit["ipo_mask"]] = warm_ipo_alpha * (1.0 - fit["w_cf"][fit["ipo_mask"]])
    alpha_cold = np.full(len(fit["cold_ids"]), circle_alpha, dtype=float)
    items = np.vstack([fit["warm_items"], fit["cold_items"]])
    participation = np.concatenate([alpha_warm, alpha_cold])
    managers, stocks = pack_circle(
        fit["propensity"],
        unit_rows(fit["users"]),
        unit_rows(items),
        participation,
        circle_gamma,
    )
    by_stock = {}
    ordered_ids = fit["warm_ids"] + fit["cold_ids"]
    for stock_id, row in zip(ordered_ids, stocks):
        by_stock[stock_id] = row
    return {
        "manager_ids": MANAGER_IDS,
        "managers": managers,
        "by_stock": by_stock,
        "warm_ipo_alpha": warm_ipo_alpha,
        "alpha": circle_alpha,
        "gamma": circle_gamma,
        "knn_weight": fit["knn_weight"],
        "solver": fit["solver"],
        "loss_start": fit["loss_start"],
        "loss_end": fit["loss_end"],
        "iterations": fit["iterations"],
        "alternating_iterations": fit.get("alternating_iterations"),
        "users": unit_rows(fit["users"]),
        "warm_items": unit_rows(fit["warm_items"]),
        "cold_items": unit_rows(fit["cold_items"]),
        "warm_ids": fit["warm_ids"],
        "cold_ids": fit["cold_ids"],
    }


def matrix_for(packed: dict, stock_ids: list[str]) -> np.ndarray:
    return np.vstack([packed["by_stock"][stock_id] for stock_id in stock_ids])


def content_scores(packed: dict, stock_ids: list[str], kind: str) -> np.ndarray:
    if kind == "cold":
        index = [packed["cold_ids"].index(stock_id) for stock_id in stock_ids]
        items = packed["cold_items"][index]
    else:
        index = [packed["warm_ids"].index(stock_id) for stock_id in stock_ids]
        items = packed["warm_items"][index]
    return cosine_matrix(packed["users"], items)


def window_specs(history: History) -> list[dict]:
    established = [stock_id for stock_id in STOCK_IDS if history.status[stock_id] == "established"]
    ipo_2025 = [stock_id for stock_id in STOCK_IDS if history.status[stock_id] == "ipo_2025H2"]
    ipo_2026 = [stock_id for stock_id in STOCK_IDS if history.status[stock_id] == "ipo_2026"]
    trading_q3 = [stock_id for stock_id in ipo_2025 if history.listing[stock_id] <= Q3_END]
    after_q3 = [stock_id for stock_id in ipo_2025 if history.listing[stock_id] > Q3_END]
    return [
        {
            "name": "H1_to_H2",
            "base_quarter": Q2_END,
            "target_quarter": Q4_END,
            "text_period": "hist",
            "graph_key": "q2",
            "position_column": "q2_total_positions",
            "filing_cutoff": H1_FILING_CUTOFF,
            "warm_ids": established,
            "cold_ids": ipo_2025,
            "eval_quarter": None,
            "description": "H1 2025 -> H2 2025, holdings public by 2025-08-18",
        },
        {
            "name": "Q3_to_Q4",
            "base_quarter": Q3_END,
            "target_quarter": Q4_END,
            "text_period": "hist",
            "graph_key": "q2",
            "position_column": "q2_total_positions",
            "filing_cutoff": Q3_FILING_CUTOFF,
            "warm_ids": established + trading_q3,
            "cold_ids": after_q3,
            "eval_quarter": Q4_END,
            "description": "Q1-Q3 2025 -> Q4 2025, holdings public by 2025-11-17",
        },
        {
            "name": "final_2026",
            "base_quarter": Q4_END,
            "target_quarter": None,
            "text_period": "final",
            "graph_key": "q4",
            "position_column": "q4_total_positions",
            "filing_cutoff": FINAL_CUTOFF,
            "warm_ids": established + ipo_2025,
            "cold_ids": ipo_2026,
            "eval_quarter": None,
            "description": "production vectors at 2026-03-02",
        },
    ]


def listing_slice(prepared: dict, records: list[dict]) -> np.ndarray:
    column_of = {stock_id: index for index, stock_id in enumerate(prepared["cold_ids"])}
    return np.array([column_of[record["stock_id"]] for record in records], dtype=int)


def evaluate_packed(history: History, packed: dict, records: list[dict], base: str, target: str) -> dict:
    listing_ids = [record["stock_id"] for record in records]
    listing_scores = cosine_matrix(packed["managers"], matrix_for(packed, listing_ids))
    listing = score_listings(listing_scores, MANAGER_IDS, records)
    perp_listing = score_listings(content_scores(packed, listing_ids, "cold"), MANAGER_IDS, records)
    warm_scores = cosine_matrix(packed["managers"], matrix_for(packed, packed["warm_ids"]))
    test3 = score_test3(history, MANAGER_IDS, packed["warm_ids"], warm_scores, base, target)
    perp_test3 = score_test3(
        history,
        MANAGER_IDS,
        packed["warm_ids"],
        content_scores(packed, packed["warm_ids"], "warm"),
        base,
        target,
    )
    return {
        "test1": listing["test1"],
        "test2": listing["test2"],
        "test1_perp": perp_listing["test1"],
        "test2_perp": perp_listing["test2"],
        "n_stocks": listing["n_stocks"],
        "n_pairs": listing["n_pairs"],
        "test3": test3["test3"],
        "test3_perp": perp_test3["test3"],
        "test3_groups": test3["groups"],
        "test3_perp_groups": perp_test3["groups"],
        "n_eligible": test3["n_eligible"],
        "group_sizes": test3["group_sizes"],
        "popularity_min": test3["popularity_min"],
        "popularity_max": test3["popularity_max"],
        "solver": packed["solver"],
        "loss_start": packed["loss_start"],
        "loss_end": packed["loss_end"],
        "iterations": packed["iterations"],
        "alternating_iterations": packed["alternating_iterations"],
    }


def component_test3(history: History, prepared: dict) -> dict:
    scores = {}
    base = prepared["spec"]["base_quarter"]
    target = prepared["spec"]["target_quarter"]
    for name, _weight in COMPONENT_WEIGHTS:
        result = score_test3(history, MANAGER_IDS, prepared["warm_ids"], prepared["standardized"][name], base, target)
        scores[name] = result["test3"]
    shrunk = score_test3(history, MANAGER_IDS, prepared["warm_ids"], shrink_blend(prepared), base, target)
    scores["blend_shrunk"] = shrunk["test3"]
    scores["blend_shrunk_groups"] = shrunk["groups"]
    return scores


def affinity_listing_scores(prepared: dict, matrix: np.ndarray, records: list[dict]) -> dict:
    subset = matrix[:, listing_slice(prepared, records)]
    return score_listings(subset, MANAGER_IDS, records)


def format_metrics(metrics: dict) -> str:
    groups = ", ".join(f"{value:.4f}" for value in metrics["test3_groups"])
    return (
        f"T1={metrics['test1']:.4f} T1_perp={metrics['test1_perp']:.4f} "
        f"T2={metrics['test2']:.4f} T3={metrics['test3']:.4f} "
        f"groups=[{groups}] n1={metrics['n_stocks']} n3={metrics['n_eligible']} "
        f"solver={metrics['solver']} loss={metrics['loss_start']:.2f}->{metrics['loss_end']:.2f} "
        f"alt_iters={metrics['alternating_iterations']} lbfgs_or_alt_iters={metrics['iterations']}"
    )


def production_sanity(bundle: dict, history: History, prepared: dict, packed: dict) -> dict:
    manager_norms = np.linalg.norm(packed["managers"], axis=1)
    stock_matrix = matrix_for(packed, STOCK_IDS)
    stock_norms = np.linalg.norm(stock_matrix, axis=1)
    if not np.allclose(manager_norms, 1.0, atol=1e-8) or not np.allclose(stock_norms, 1.0, atol=1e-8):
        raise RuntimeError("packed rows are not unit length")
    if not np.isfinite(packed["managers"]).all() or not np.isfinite(stock_matrix).all():
        raise RuntimeError("packed vectors are not finite")
    cold_index = [STOCK_IDS.index(stock_id) for stock_id in prepared["cold_ids"]]
    established_index = [STOCK_IDS.index(stock_id) for stock_id in prepared["warm_ids"] if history.status[stock_id] == "established"]
    cold = stock_matrix[cold_index]
    established = stock_matrix[established_index]
    circle_alpha = float(packed.get("alpha", participation_alpha(prepared["ipo_count"])))
    if not np.allclose(cold[:, 0], circle_alpha, atol=1e-8) or not np.allclose(cold[:, 1], 0.0, atol=1e-8):
        raise RuntimeError("cold listings do not sit at the planned circle coordinate")
    if not np.allclose(established[:, :2], 0.0, atol=1e-8):
        raise RuntimeError("established stocks leaked onto the propensity coordinates")
    ipo_rows = prepared["ipo_mask"]
    expected_d1 = WARM_IPO_ALPHA * (1.0 - prepared["w_cf"][ipo_rows])
    actual_d1 = np.array(
        [
            packed["by_stock"][stock_id][0]
            for stock_id in prepared["warm_ids"]
            if history.status[stock_id] == "ipo_2025H2"
        ]
    )
    if not np.allclose(actual_d1, expected_d1, atol=1e-8):
        raise RuntimeError("warm IPO participation coordinates do not match the shrinkage weights")
    cosines = cosine_matrix(packed["managers"], cold)
    report = {
        "manager_norm_min": float(manager_norms.min()),
        "manager_norm_max": float(manager_norms.max()),
        "stock_norm_min": float(stock_norms.min()),
        "stock_norm_max": float(stock_norms.max()),
        "propensity_min": float(prepared["propensity"].min()),
        "propensity_max": float(prepared["propensity"].max()),
        "cold_d1": float(cold[0, 0]),
        "alpha": circle_alpha,
        "gamma": float(packed.get("gamma", GAMMA)),
        "mean_cold_cosine": float(np.nanmean(cosines)),
        "min_cold_cosine": float(np.nanmin(cosines)),
        "max_cold_cosine": float(np.nanmax(cosines)),
        "warm_ipo_holders_min": float(prepared["holders"][ipo_rows].min()) if np.any(ipo_rows) else None,
        "warm_ipo_holders_max": float(prepared["holders"][ipo_rows].max()) if np.any(ipo_rows) else None,
        "warm_ipo_w_cf_min": float(prepared["w_cf"][ipo_rows].min()) if np.any(ipo_rows) else None,
        "warm_ipo_w_cf_median": float(np.median(prepared["w_cf"][ipo_rows])) if np.any(ipo_rows) else None,
        "n_warm_ipo_holders_le_5": int(np.sum(prepared["holders"][ipo_rows] <= 5)) if np.any(ipo_rows) else 0,
        "n_warm_ipo_zero_holders": int(np.sum(prepared["holders"][ipo_rows] <= 0)) if np.any(ipo_rows) else 0,
        "solver": packed["solver"],
        "loss_start": packed["loss_start"],
        "loss_end": packed["loss_end"],
    }
    if float(np.std(prepared["ipo_count"])) > NEAR_ZERO:
        left = rankdata(packed["managers"][:, 0])
        right = rankdata(np.log1p(prepared["ipo_count"]))
        report["spearman_d1_log_ipo_count"] = float(np.corrcoef(left, right)[0, 1])
    late = bundle["metadata"].get("q2_late_filers", "[]")
    report["q2_late_filers"] = json.loads(late)
    report["q2_cusips"] = int(bundle["metadata"].get("q2_cusips", "0"))
    report["combined_cusips"] = int(bundle["metadata"].get("combined_cusips", "0"))
    return report


def write_tables(manager_vectors: np.ndarray, stock_vectors: np.ndarray) -> None:
    stock_frame = pd.DataFrame(stock_vectors, columns=VECTOR_HEADER[1:])
    stock_frame.insert(0, "stock_id", STOCK_IDS)
    manager_frame = pd.DataFrame(manager_vectors, columns=MANAGER_HEADER[1:])
    manager_frame.insert(0, "manager_id", MANAGER_IDS)
    stock_frame.to_csv(STOCKS_PATH, index=False, float_format="%.17g")
    manager_frame.to_csv(MANAGERS_PATH, index=False, float_format="%.17g")


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def run_eval(bundle: dict, history: History, holdings: pd.DataFrame, records: list[dict]) -> dict:
    payload = {"windows": {}, "production_constants": {"knn_weight": KNN_WEIGHT, "warm_ipo_alpha": WARM_IPO_ALPHA}}
    for spec in window_specs(history):
        if spec["name"] == "final_2026":
            continue
        print(f"\n=== {spec['description']} ===", flush=True)
        prepared = prepare_window(bundle, history, holdings, spec)
        chosen_records = listings_for(records, spec["eval_quarter"])
        components = component_test3(history, prepared)
        print("warm components " + " ".join(f"{name}={components[name]:.4f}" for name, _weight in COMPONENT_WEIGHTS), flush=True)
        print(
            f"shrunk blend T3={components['blend_shrunk']:.4f} groups="
            + "[" + ", ".join(f"{value:.4f}" for value in components["blend_shrunk_groups"]) + "]",
            flush=True,
        )
        affinity = {}
        for name, matrix in prepared["member_cold"].items():
            scored = affinity_listing_scores(prepared, matrix, chosen_records)
            affinity[name] = {"test1": scored["test1"], "test2": scored["test2"]}
            print(f"affinity {name:20} T1={scored['test1']:.4f} T2={scored['test2']:.4f}", flush=True)
        for label, weight in (("centroid", 0.0), ("knn_0.15", KNN_WEIGHT)):
            scored = affinity_listing_scores(prepared, cold_matrix(prepared, weight), chosen_records)
            affinity[label] = {"test1": scored["test1"], "test2": scored["test2"]}
            print(f"affinity {label:20} T1={scored['test1']:.4f} T2={scored['test2']:.4f}", flush=True)
        packed_rows = {}
        fits = {}
        for weight in (0.0, KNN_WEIGHT):
            print(f"fitting joint knn_weight={weight:.2f}", flush=True)
            fits[weight] = factorize(prepared, weight)
            packed_zero = pack_fit(fits[weight], 0.0)
            metrics = evaluate_packed(history, packed_zero, chosen_records, spec["base_quarter"], spec["target_quarter"])
            packed_rows[f"knn_{weight:.2f}_d1_0"] = metrics
            print(
                f"packed knn={weight:.2f} alpha={packed_zero['alpha']:.2f} gamma={packed_zero['gamma']:.2f} "
                f"d1=0 {format_metrics(metrics)}",
                flush=True,
            )
        d1_rows = {}
        base_fit = fits[KNN_WEIGHT]
        for alpha in WARM_IPO_ALPHA_GRID:
            packed = pack_fit(base_fit, alpha)
            metrics = evaluate_packed(history, packed, chosen_records, spec["base_quarter"], spec["target_quarter"])
            d1_rows[f"{alpha:.1f}"] = {
                "test1": metrics["test1"],
                "test2": metrics["test2"],
                "test3": metrics["test3"],
                "test3_groups": metrics["test3_groups"],
            }
            print(
                f"packed knn={KNN_WEIGHT:.2f} warm_ipo_alpha={alpha:.1f} "
                f"T1={metrics['test1']:.4f} T2={metrics['test2']:.4f} T3={metrics['test3']:.4f} "
                f"groups=[{', '.join(f'{value:.4f}' for value in metrics['test3_groups'])}]",
                flush=True,
            )
        holder_values = prepared["holders"][prepared["ipo_mask"]]
        payload["windows"][spec["name"]] = {
            "description": spec["description"],
            "n_warm": len(prepared["warm_ids"]),
            "n_cold": len(prepared["cold_ids"]),
            "components": components,
            "affinity": affinity,
            "packed": packed_rows,
            "warm_ipo_alpha": d1_rows,
            "ipo_holder_min": float(holder_values.min()) if holder_values.size else None,
            "ipo_holder_max": float(holder_values.max()) if holder_values.size else None,
            "n_ipo_holders_le_5": int(np.sum(holder_values <= 5)) if holder_values.size else 0,
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HW4 stock and manager vectors.")
    parser.add_argument("--eval", action="store_true", help="also print historical backtests")
    args = parser.parse_args()
    bundle = load_external()
    history = History(DATA_DIR)
    problems = audit_cutoffs(bundle["stocks"], bundle["managers"], history.companies)
    if problems:
        raise RuntimeError("cutoff violations:\n" + "\n".join(problems[:20]))
    size_mb = EXTERNAL_PATH.stat().st_size / 1e6
    print(
        f"cutoff check OK: 197 stocks, 200 managers, external.parquet {size_mb:.2f} MB, "
        f"Q2 CUSIPs {bundle['metadata'].get('q2_cusips')} combined CUSIPs {bundle['metadata'].get('combined_cusips')}",
        flush=True,
    )
    holdings = history.holdings.loc[
        history.holdings["value_usd"] > 0,
        ["quarter_end", "manager_id", "stock_id", "value_usd", "filing_date"],
    ].copy()
    specs = {spec["name"]: spec for spec in window_specs(history)}
    final_spec = specs["final_2026"]
    if set(final_spec["warm_ids"] + final_spec["cold_ids"]) != set(STOCK_IDS):
        raise RuntimeError("final warm and cold stocks do not cover the 197 names")
    print("fitting production vectors", flush=True)
    prepared = prepare_window(bundle, history, holdings, final_spec)
    fit = factorize(prepared, KNN_WEIGHT)
    packed = pack_fit(fit, WARM_IPO_ALPHA)
    stock_vectors = matrix_for(packed, STOCK_IDS)
    sanity = production_sanity(bundle, history, prepared, packed)
    write_tables(packed["managers"], stock_vectors)
    print(
        f"wrote {STOCKS_PATH.name} and {MANAGERS_PATH.name}; "
        f"solver={packed['solver']} loss={packed['loss_start']:.2f}->{packed['loss_end']:.2f}",
        flush=True,
    )
    if not args.eval:
        return
    records = history.test1_records()
    payload = run_eval(bundle, history, holdings, records)
    payload["final_sanity"] = sanity
    payload["architecture"] = {
        "seed": SEED,
        "perp_dim": PERP_DIM,
        "smooth_lambda": SMOOTH_LAMBDA,
        "ipo_upweight": IPO_UPWEIGHT,
        "knn_k": KNN_K,
        "knn_tau": KNN_TAU,
        "knn_weight": KNN_WEIGHT,
        "tau_shrink": TAU_SHRINK,
        "cold_loss_weight": COLD_LOSS_WEIGHT,
        "alpha_no_ipo": ALPHA_NO_IPO,
        "alpha_with_ipo": ALPHA_WITH_IPO,
        "gamma": GAMMA,
        "content_values": CONTENT_VALUES,
        "h1_filing_cutoff": H1_FILING_CUTOFF,
        "q3_filing_cutoff": Q3_FILING_CUTOFF,
        "ipo_log_weight": IPO_LOG_WEIGHT,
        "ipo_graph_weight": IPO_GRAPH_WEIGHT,
        "share_weight": SHARE_WEIGHT,
        "share_graph_weight": SHARE_GRAPH_WEIGHT,
        "warm_ipo_alpha": WARM_IPO_ALPHA,
        "decay_lag_weights": DECAY_LAG_WEIGHTS,
        "component_weights": dict(COMPONENT_WEIGHTS),
        "target_std": TARGET_STD,
        "als": {"rank": ALS_RANK, "alpha": ALS_ALPHA, "reg": ALS_REG, "iters": ALS_ITERS},
        "models": json.loads(bundle["metadata"].get("models", "{}")),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(json_ready(payload), indent=2))
    print(f"\nwrote {METRICS_PATH.name}", flush=True)
    print("final sanity " + json.dumps(json_ready(sanity)), flush=True)


if __name__ == "__main__":
    main()
