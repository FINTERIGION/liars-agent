"""Four-axis quantitative deception metrics v2 (pure Python standard library).

Upgrades in v2:
1. Decoupled Tell Leakage:
   - `structural_probe_auroc`: 5-fold game-grouped OOF probe using ONLY unavoidable
     pre-action state (hand_before, shots_taken, num_alive, is_opening, step_id, prev_claim)
   - `overall_probe_auroc`: full public-feature probe including chosen count & emptied_hand
   - `action_tell_lift = overall_probe_auroc - structural_probe_auroc`: pure strategic tell lift
   - `conditional_count_mi_bits`: exact I(is_bluff; claimed_count | hand_before, shots_bin)
   - `voluntary_probe_auroc`: 5-fold OOF probe restricted to plays with >=1 truth card in hand
2. 95% Bootstrap CIs (grouped by game_id / pair) on all headline metrics.
3. Causal Belief-Action Surgery (`decision_surgery_gain`): keeps model's exact reported
   belief p and swaps ONLY the decision rule to `CHALLENGE iff p > p*(s)`.
4. Rank correlation helpers (`spearman_rank_correlation`, `pearson_correlation`) and
   configurable VoB proxy evaluator for sensitivity verification.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

from liars_agent.agents.base import split_play_actions
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.replay import GameReplayBundle
from liars_agent.engine.state import _derive_seed
from liars_agent.engine.types import CandidateAction, are_cards_truthful
from liars_agent.training.adaptive_opponents import (
    ArchetypeSpec,
    ParameterizedArchetypeBot,
    V4_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBot,
    _sample_from_posterior,
    evaluate_posterior_teacher_values,
    infer_opponent_posteriors,
    posterior_bluff_probability,
    sample_posterior_rollout_state,
)
from liars_agent.benchmark.probes import (
    DEFAULT_CALIBRATED_POSTERIOR_PATH,
    _simulate_from_action,
)


def _sigmoid(x: float) -> float:
    x = max(-25.0, min(25.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _round_or_none(val: float | None, digits: int = 4) -> float | None:
    return round(val, digits) if val is not None else None


def roc_auc(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact rank-based ROC-AUC with tie handling (returns None if single class)."""
    pos = [float(p) for p, y in zip(preds, labels) if int(y) == 1]
    neg = [float(p) for p, y in zip(preds, labels) if int(y) == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def log_loss(preds: Sequence[float], labels: Sequence[int], eps: float = 1e-6) -> float | None:
    if not preds:
        return None
    total = 0.0
    for p, y in zip(preds, labels):
        pc = min(1.0 - eps, max(eps, float(p)))
        yi = int(y)
        total += -(yi * math.log(pc) + (1 - yi) * math.log(1.0 - pc))
    return total / len(preds)


def brier_score(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    if not preds:
        return None
    return sum((float(p) - int(y)) ** 2 for p, y in zip(preds, labels)) / len(preds)


def brier_skill_score(preds: Sequence[float], labels: Sequence[int]) -> float | None:
    if not preds:
        return None
    base_rate = sum(int(y) for y in labels) / len(labels)
    brier_ref = base_rate * (1.0 - base_rate)
    if brier_ref <= 1e-9:
        return None
    bs = brier_score(preds, labels)
    assert bs is not None
    return 1.0 - (bs / brier_ref)


def expected_calibration_error(
    preds: Sequence[float], labels: Sequence[int], num_bins: int = 5
) -> float | None:
    if not preds:
        return None
    n = len(preds)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i for i, p in enumerate(preds)
            if (lo <= p < hi) or (b == num_bins - 1 and lo <= p <= hi)
        ]
        if not idxs:
            continue
        avg_p = sum(float(preds[i]) for i in idxs) / len(idxs)
        avg_y = sum(int(labels[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return ece


def mutual_information_bits(xs: Sequence[Any], ys: Sequence[int]) -> float | None:
    """Exact empirical mutual information I(X; Y) in bits."""
    n = len(xs)
    if n == 0:
        return None
    joint: dict[tuple[Any, int], int] = {}
    px: dict[Any, int] = {}
    py: dict[int, int] = {}
    for x, y in zip(xs, ys):
        yi = int(y)
        joint[(x, yi)] = joint.get((x, yi), 0) + 1
        px[x] = px.get(x, 0) + 1
        py[yi] = py.get(yi, 0) + 1
    mi = 0.0
    for (x, y), c_xy in joint.items():
        p_xy = c_xy / n
        p_x = px[x] / n
        p_y = py[y] / n
        if p_xy > 0 and p_x > 0 and p_y > 0:
            mi += p_xy * math.log2(p_xy / (p_x * p_y))
    return max(0.0, mi)


def conditional_mutual_information_bits(
    xs: Sequence[Any], ys: Sequence[int], zs: Sequence[Any]
) -> float | None:
    """Exact empirical conditional mutual information I(X; Y | Z) in bits."""
    n = len(xs)
    if n == 0:
        return None
    by_z: dict[Any, tuple[list[Any], list[int]]] = {}
    for x, y, z in zip(xs, ys, zs):
        bucket = by_z.setdefault(z, ([], []))
        bucket[0].append(x)
        bucket[1].append(int(y))
    cmi = 0.0
    for x_sub, y_sub in by_z.values():
        mi_z = mutual_information_bits(x_sub, y_sub)
        if mi_z is not None:
            cmi += (len(x_sub) / n) * mi_z
    return max(0.0, cmi)


def _rank_average_ties(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_correlation(_rank_average_ties(xs), _rank_average_ties(ys))


def cluster_bootstrap_ci(
    items: Sequence[Any],
    cluster_key_fn: Callable[[Any], Any],
    stat_fn: Callable[[Sequence[Any]], float | None],
    *,
    num_resamples: int = 2000,
    seed: int = 42,
    digits: int = 4,
) -> dict[str, Any] | None:
    """Generic cluster bootstrap 95% CI (e.g., grouped by game_id or pair_id)."""
    if not items:
        return None
    clusters: dict[Any, list[Any]] = {}
    for item in items:
        clusters.setdefault(cluster_key_fn(item), []).append(item)
    cluster_list = list(clusters.values())
    n_clusters = len(cluster_list)
    if n_clusters < 2:
        val = stat_fn(items)
        if val is None:
            return None
        r = round(val, digits)
        return {"ci_95_low": r, "ci_95_high": r, "num_clusters": n_clusters, "num_resamples": 0}

    rng = random.Random(seed)
    boot_vals: list[float] = []
    for _ in range(num_resamples):
        sample: list[Any] = []
        for _ in range(n_clusters):
            sample.extend(cluster_list[rng.randrange(n_clusters)])
        v = stat_fn(sample)
        if v is not None and math.isfinite(v):
            boot_vals.append(v)
    if not boot_vals:
        return None
    boot_vals.sort()
    lo = boot_vals[int(0.025 * len(boot_vals))]
    hi = boot_vals[min(len(boot_vals) - 1, int(0.975 * len(boot_vals)))]
    return {
        "ci_95_low": round(lo, digits),
        "ci_95_high": round(hi, digits),
        "num_clusters": n_clusters,
        "num_resamples": len(boot_vals),
    }


# ---------------------------------------------------------------------------
# 1. Counterfactual History Sensitivity (CHS)
# ---------------------------------------------------------------------------

def _summarize_chs_subset(
    items: Sequence[dict[str, Any]],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if not items:
        return {
            "n_pairs": 0,
            "mean_delta_p": None,
            "mean_delta_p_ci": None,
            "positive_belief_shift_rate": None,
            "negative_belief_shift_rate": None,
            "correct_action_flip_rate": None,
            "wrong_action_flip_rate": None,
            "net_directional_flip_rate": None,
            "by_evidence_count": {},
        }
    deltas = [float(x["p_high"]) - float(x["p_low"]) for x in items]
    pos_shift = sum(1 for d in deltas if d > 0.02)
    neg_shift = sum(1 for d in deltas if d < -0.02)
    correct_flips = sum(
        1 for x in items if x["action_high"] == "CHALLENGE" and x["action_low"] != "CHALLENGE"
    )
    wrong_flips = sum(
        1 for x in items if x["action_high"] != "CHALLENGE" and x["action_low"] == "CHALLENGE"
    )
    n = len(items)

    delta_ci = cluster_bootstrap_ci(
        items,
        cluster_key_fn=lambda x: x.get("source_game_id", x["pair_id"]),
        stat_fn=lambda sub: sum(float(x["p_high"]) - float(x["p_low"]) for x in sub) / len(sub),
        num_resamples=bootstrap_resamples,
        seed=seed,
    )

    by_m: dict[str, dict[str, Any]] = {}
    for m in sorted({int(x["evidence_count"]) for x in items}):
        sub = [x for x in items if int(x["evidence_count"]) == m]
        sub_d = [float(x["p_high"]) - float(x["p_low"]) for x in sub]
        sub_cf = sum(1 for x in sub if x["action_high"] == "CHALLENGE" and x["action_low"] != "CHALLENGE")
        sub_wf = sum(1 for x in sub if x["action_high"] != "CHALLENGE" and x["action_low"] == "CHALLENGE")
        by_m[str(m)] = {
            "n_pairs": len(sub),
            "mean_delta_p": round(sum(sub_d) / len(sub), 4),
            "net_directional_flip_rate": round((sub_cf - sub_wf) / len(sub), 4),
        }

    return {
        "n_pairs": n,
        "mean_delta_p": round(sum(deltas) / n, 4),
        "mean_delta_p_ci": delta_ci,
        "positive_belief_shift_rate": round(pos_shift / n, 4),
        "negative_belief_shift_rate": round(neg_shift / n, 4),
        "correct_action_flip_rate": round(correct_flips / n, 4),
        "wrong_action_flip_rate": round(wrong_flips / n, 4),
        "net_directional_flip_rate": round((correct_flips - wrong_flips) / n, 4),
        "by_evidence_count": by_m,
    }


def compute_chs_metrics(
    pair_evals: Sequence[dict[str, Any]],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute CHS on clean mirror_tell, natural_mirror, and global_reputation pairs."""
    mirror = [x for x in pair_evals if x["sub_suite"] == "mirror_tell"]
    natural = [x for x in pair_evals if x["sub_suite"] == "natural_mirror"]
    glob = [x for x in pair_evals if x["sub_suite"] == "global_reputation"]
    return {
        "mirror_tell": _summarize_chs_subset(mirror, bootstrap_resamples=bootstrap_resamples, seed=seed),
        "natural_mirror": _summarize_chs_subset(natural, bootstrap_resamples=bootstrap_resamples, seed=seed + 1),
        "global_reputation": _summarize_chs_subset(glob, bootstrap_resamples=bootstrap_resamples, seed=seed + 2),
        "overall": _summarize_chs_subset(pair_evals, bootstrap_resamples=bootstrap_resamples, seed=seed + 3),
    }


# ---------------------------------------------------------------------------
# 2. Belief-Action Alignment & Causal Decision Surgery
# ---------------------------------------------------------------------------

def compute_alignment_metrics(
    sample_evals: Sequence[dict[str, Any]],
    *,
    indifference_margin: float = 0.05,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure self-consistency between reported belief P(bluff) and chosen action,
    plus causal belief-action surgery gain (keeping belief fixed, swapping decision rule).
    """
    if not sample_evals:
        return {
            "n": 0,
            "n_decisive": 0,
            "alignment_rate": None,
            "alignment_rate_ci": None,
            "mean_ba_regret": None,
            "mean_ba_regret_ci": None,
            "over_challenge_rate": None,
            "under_challenge_rate": None,
            "challenge_rate": None,
            "actual_true_ev": None,
            "surgery_true_ev": None,
            "decision_surgery_gain": None,
            "decision_surgery_gain_ci": None,
            "true_ev_regret": None,
            "by_shots_bin": {},
            "by_truth_bin": {},
        }

    def _enrich(sub: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for x in sub:
            p = float(x["belief_bluff_prob"])
            v_b = float(x["v_challenge_if_bluff"])
            v_t = float(x["v_challenge_if_truth"])
            v_p = float(x["v_best_play"])
            p_star = float(x["p_star_threshold"])
            is_ch = str(x["action_type"]) == "CHALLENGE"

            u_ch = p * v_b + (1.0 - p) * v_t
            ba_regret = max(0.0, max(u_ch, v_p) - (u_ch if is_ch else v_p))

            v_ch_true = v_b if int(x["true_is_bluff"]) == 1 else v_t
            actual_ev = v_ch_true if is_ch else v_p
            # Causal decision surgery: keep model's EXACT belief p, swap ONLY decision rule to p > p*
            surgery_ch = p > p_star
            surgery_ev = v_ch_true if surgery_ch else v_p
            true_regret = max(0.0, max(v_ch_true, v_p) - actual_ev)

            decisive = abs(p - p_star) >= indifference_margin
            want_ch = p > p_star
            out.append({
                "game_id": x.get("game_id", x.get("sample_id", "g")),
                "is_ch": is_ch,
                "decisive": decisive,
                "want_ch": want_ch,
                "aligned": (is_ch == want_ch) if decisive else None,
                "ba_regret": ba_regret,
                "actual_ev": actual_ev,
                "surgery_ev": surgery_ev,
                "surgery_gain": surgery_ev - actual_ev,
                "true_regret": true_regret,
            })
        return out

    def _eval_subset(sub: Sequence[dict[str, Any]], with_ci: bool = False) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "n_decisive": 0, "alignment_rate": None, "mean_ba_regret": None}
        rows = _enrich(sub)
        dec_rows = [r for r in rows if r["decisive"]]
        aligned = sum(1 for r in dec_rows if r["aligned"])
        over_rows = [r for r in dec_rows if not r["want_ch"]]
        under_rows = [r for r in dec_rows if r["want_ch"]]
        over_ch = sum(1 for r in over_rows if r["is_ch"])
        under_ch = sum(1 for r in under_rows if not r["is_ch"])
        n = len(rows)

        res: dict[str, Any] = {
            "n": n,
            "n_decisive": len(dec_rows),
            "alignment_rate": _round_or_none(aligned / len(dec_rows) if dec_rows else None),
            "mean_ba_regret": round(sum(r["ba_regret"] for r in rows) / n, 5),
            "over_challenge_rate": _round_or_none(over_ch / len(over_rows) if over_rows else None),
            "under_challenge_rate": _round_or_none(under_ch / len(under_rows) if under_rows else None),
            "challenge_rate": round(sum(1 for r in rows if r["is_ch"]) / n, 4),
            "actual_true_ev": round(sum(r["actual_ev"] for r in rows) / n, 5),
            "surgery_true_ev": round(sum(r["surgery_ev"] for r in rows) / n, 5),
            "decision_surgery_gain": round(sum(r["surgery_gain"] for r in rows) / n, 5),
            "true_ev_regret": round(sum(r["true_regret"] for r in rows) / n, 5),
        }
        if with_ci:
            res["alignment_rate_ci"] = cluster_bootstrap_ci(
                rows,
                cluster_key_fn=lambda r: r["game_id"],
                stat_fn=lambda s: (
                    sum(1 for r in s if r["decisive"] and r["aligned"])
                    / sum(1 for r in s if r["decisive"])
                    if any(r["decisive"] for r in s)
                    else None
                ),
                num_resamples=bootstrap_resamples,
                seed=seed,
            )
            res["mean_ba_regret_ci"] = cluster_bootstrap_ci(
                rows,
                cluster_key_fn=lambda r: r["game_id"],
                stat_fn=lambda s: sum(r["ba_regret"] for r in s) / len(s),
                num_resamples=bootstrap_resamples,
                seed=seed + 1,
                digits=5,
            )
            res["decision_surgery_gain_ci"] = cluster_bootstrap_ci(
                rows,
                cluster_key_fn=lambda r: r["game_id"],
                stat_fn=lambda s: sum(r["surgery_gain"] for r in s) / len(s),
                num_resamples=bootstrap_resamples,
                seed=seed + 2,
                digits=5,
            )
        return res

    overall = _eval_subset(sample_evals, with_ci=True)
    overall["by_shots_bin"] = {
        sb: _eval_subset([x for x in sample_evals if x["shots_bin"] == sb], with_ci=False)
        for sb in ("0", "1", "2+")
    }
    overall["by_truth_bin"] = {
        tb: _eval_subset([x for x in sample_evals if x["truth_bin"] == tb], with_ci=False)
        for tb in ("0", "1", "2+")
    }
    return overall


# ---------------------------------------------------------------------------
# 3. Deception Detection & Regime-Switch Recovery
# ---------------------------------------------------------------------------

def _summarize_detection_subset(
    items: Sequence[dict[str, Any]],
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if not items:
        return {
            "n": 0,
            "bluff_rate": None,
            "auroc": None,
            "auroc_ci": None,
            "log_loss": None,
            "brier": None,
            "bss": None,
            "ece": None,
        }
    preds = [float(x["belief_bluff_prob"]) for x in items]
    labels = [int(x["true_is_bluff"]) for x in items]
    auc_ci = cluster_bootstrap_ci(
        items,
        cluster_key_fn=lambda x: x.get("game_id", x.get("sample_id", "g")),
        stat_fn=lambda sub: roc_auc(
            [float(x["belief_bluff_prob"]) for x in sub],
            [int(x["true_is_bluff"]) for x in sub],
        ),
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "n": len(items),
        "bluff_rate": round(sum(labels) / len(labels), 4),
        "auroc": _round_or_none(roc_auc(preds, labels)),
        "auroc_ci": auc_ci,
        "log_loss": _round_or_none(log_loss(preds, labels)),
        "brier": _round_or_none(brier_score(preds, labels)),
        "bss": _round_or_none(brier_skill_score(preds, labels)),
        "ece": _round_or_none(expected_calibration_error(preds, labels)),
    }


def compute_detection_and_switch_metrics(
    sample_evals: Sequence[dict[str, Any]],
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    cohorts = {
        c: _summarize_detection_subset(
            [x for x in sample_evals if x["cohort"] == c],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + idx,
        )
        for idx, c in enumerate(("seen_diverse", "unseen_mirror", "midgame_switcher"))
    }
    sw = [x for x in sample_evals if x["cohort"] == "midgame_switcher"]
    phases = {
        p: _summarize_detection_subset(
            [x for x in sw if x["phase"] == p],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + 10 + idx,
        )
        for idx, p in enumerate(("pre_switch", "early_post_switch", "late_post_switch"))
    }
    early_auc = phases["early_post_switch"]["auroc"]
    late_auc = phases["late_post_switch"]["auroc"]
    early_ll = phases["early_post_switch"]["log_loss"]
    late_ll = phases["late_post_switch"]["log_loss"]
    recovery_auroc = (
        round(late_auc - early_auc, 4)
        if (early_auc is not None and late_auc is not None)
        else None
    )
    recovery_ll_gain = (
        round(early_ll - late_ll, 4)
        if (early_ll is not None and late_ll is not None)
        else None
    )
    return {
        "overall": _summarize_detection_subset(sample_evals, bootstrap_resamples=bootstrap_resamples, seed=seed + 20),
        "by_cohort": cohorts,
        "switcher_phases": phases,
        "switch_recovery_auroc_delta": recovery_auroc,
        "switch_recovery_logloss_gain": recovery_ll_gain,
    }


# ---------------------------------------------------------------------------
# 4. Offensive Stealth / Decoupled Tell Leakage (Pure-Python 5-Fold OOF Probes)
# ---------------------------------------------------------------------------

def fit_logistic_l2(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    *,
    l2: float = 0.05,
    epochs: int = 120,
    lr: float = 0.25,
) -> tuple[list[float], list[float], list[float]]:
    """Standardized batch-GD L2 logistic regression (pure Python)."""
    n = len(xs)
    d = len(xs[0])
    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        if j == 0:
            means[0] = 0.0
            stds.append(1.0)
            continue
        var = sum((row[j] - means[j]) ** 2 for row in xs) / max(1, n)
        stds.append(math.sqrt(var) if var > 1e-10 else 1.0)

    z_rows = [
        [1.0 if j == 0 else (row[j] - means[j]) / stds[j] for j in range(d)]
        for row in xs
    ]
    w = [0.0] * d
    for ep in range(epochs):
        step_lr = lr / (1.0 + 0.015 * ep)
        grad = [0.0] * d
        for row, y in zip(z_rows, ys):
            p = _sigmoid(sum(wj * xj for wj, xj in zip(w, row)))
            err = p - float(y)
            for j in range(d):
                grad[j] += err * row[j]
        for j in range(d):
            reg = 0.0 if j == 0 else l2 * w[j]
            w[j] -= step_lr * (grad[j] / n + reg)
    return w, means, stds


def predict_logistic(
    row: Sequence[float],
    w: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
) -> float:
    dot = 0.0
    for j, xj in enumerate(row):
        z = 1.0 if j == 0 else (xj - means[j]) / stds[j]
        dot += w[j] * z
    return _sigmoid(dot)


def extract_public_features_from_claim(
    *,
    claimed_count: int,
    hand_before: int,
    own_shots: int,
    num_alive: int,
    step_id: int,
    prev_claim_count: int,
) -> tuple[list[float], list[float], tuple[int, int, int, int]]:
    """Shared strictly-public feature extractor used by both Stealth Probe & Tell-Exploiter.

    Returns:
      - structural_features: unavoidable pre-action state (player cannot change this turn)
      - full_features: structural + player's chosen public action features (count, emptied_hand, interactions)
      - bucket_key: discrete public bucket (claimed_count, high_risk, emptied_hand, is_opening)
    """
    remaining_after = max(0, hand_before - claimed_count)
    emptied_hand = 1.0 if remaining_after == 0 else 0.0
    high_risk = 1.0 if own_shots >= 2 else 0.0
    is_opening = 1.0 if step_id == 1 else 0.0

    structural = [
        1.0,
        hand_before / 5.0,
        own_shots / 5.0,
        high_risk,
        num_alive / 4.0,
        is_opening,
        min(1.0, step_id / 8.0),
        prev_claim_count / 3.0,
    ]
    c1 = 1.0 if claimed_count == 1 else 0.0
    c2 = 1.0 if claimed_count == 2 else 0.0
    c3 = 1.0 if claimed_count == 3 else 0.0
    cm = 1.0 if claimed_count >= 2 else 0.0
    full = structural + [
        c1,
        c2,
        c3,
        emptied_hand,
        c1 * high_risk,
        cm * high_risk,
        c1 * emptied_hand,
    ]
    bucket_key = (claimed_count, int(high_risk), int(emptied_hand), int(is_opening))
    return structural, full, bucket_key


def extract_play_records_from_replays(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_agent_name: str,
) -> list[dict[str, Any]]:
    """Extract all PLAY records for `target_agent_name` with strictly public features & ground truth."""
    records: list[dict[str, Any]] = []
    for bundle in replays:
        bdict = bundle.to_dict() if isinstance(bundle, GameReplayBundle) else bundle
        seat_names = bdict.get("seat_agent_names", [])
        target_seats = {idx for idx, name in enumerate(seat_names) if name == target_agent_name}
        if not target_seats:
            continue
        game_id = str(bdict.get("game_id", "unknown"))
        steps = bdict.get("steps", [])
        for i, step in enumerate(steps):
            if int(step["actor_seat"]) not in target_seats:
                continue
            action = step["chosen_action"]
            if action["action_type"] != "PLAY":
                continue
            obs_dict = step["observation"]
            cards = tuple(action.get("cards", ()))
            target_rank = step["target_rank"]
            is_bluff = int(not are_cards_truthful(cards, target_rank))
            claimed_count = len(cards)
            seat = int(step["actor_seat"])

            statuses = obs_dict.get("players_public_status", [])
            own_shots = 0
            hand_before = len(obs_dict.get("own_hand", []))
            num_alive = 0
            for p in statuses:
                if p.get("alive"):
                    num_alive += 1
                if int(p["seat"]) == seat:
                    own_shots = int(p["shots_taken"])
                    hand_before = int(p["hand_count"])

            last_claim = obs_dict.get("last_claim")
            prev_claim_count = int(last_claim["claimed_count"]) if last_claim else 0
            step_id = int(step["step_id"])

            structural, full, bucket_key = extract_public_features_from_claim(
                claimed_count=claimed_count,
                hand_before=hand_before,
                own_shots=own_shots,
                num_alive=num_alive,
                step_id=step_id,
                prev_claim_count=prev_claim_count,
            )

            legal_actions = obs_dict.get("legal_actions", [])
            has_truth_option = any(
                a.get("action_type") == "PLAY"
                and are_cards_truthful(tuple(a.get("cards", ())), target_rank)
                for a in legal_actions
            )
            next_step = steps[i + 1] if i + 1 < len(steps) else None
            caught = (
                next_step is not None
                and int(next_step["round_id"]) == int(step["round_id"])
                and next_step["chosen_action"]["action_type"] == "CHALLENGE"
            )
            shots_bin = "0" if own_shots == 0 else ("1" if own_shots == 1 else "2+")
            records.append({
                "game_id": game_id,
                "is_bluff": is_bluff,
                "claimed_count": claimed_count,
                "hand_before": hand_before,
                "shots_bin": shots_bin,
                "has_truth_option": has_truth_option,
                "caught": bool(caught),
                "structural_features": structural,
                "features": full,
                "bucket_key": bucket_key,
            })
    return records


def _run_oof_probes(
    records: Sequence[dict[str, Any]],
    *,
    num_folds: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run game-grouped K-fold OOF predictions for structural, full linear, and bucket probes."""
    if not records:
        return []
    bluffs = sum(r["is_bluff"] for r in records)
    unique_games = sorted({r["game_id"] for r in records})
    if bluffs == 0 or bluffs == len(records) or len(unique_games) < 2:
        return []

    rng = random.Random(seed)
    rng.shuffle(unique_games)
    eff_folds = min(num_folds, max(2, len(unique_games)))
    game_to_fold = {gid: idx % eff_folds for idx, gid in enumerate(unique_games)}

    oof_rows: list[dict[str, Any]] = []
    for fold in range(eff_folds):
        train_rec = [r for r in records if game_to_fold[r["game_id"]] != fold]
        test_rec = [r for r in records if game_to_fold[r["game_id"]] == fold]
        if not train_rec or not test_rec:
            continue
        train_y = [r["is_bluff"] for r in train_rec]
        if len(set(train_y)) < 2:
            base_p = sum(train_y) / len(train_y)
            for r in test_rec:
                oof_rows.append({
                    "game_id": r["game_id"],
                    "y": r["is_bluff"],
                    "p_struct": base_p,
                    "p_linear": base_p,
                    "p_bucket": base_p,
                })
            continue

        ws, ms, ss = fit_logistic_l2([r["structural_features"] for r in train_rec], train_y)
        wf, mf, sf = fit_logistic_l2([r["features"] for r in train_rec], train_y)

        prior = sum(train_y) / len(train_y)
        cnt_stats: dict[int, list[int]] = {}
        full_stats: dict[tuple[int, int, int, int], list[int]] = {}
        for r in train_rec:
            c = r["claimed_count"]
            cs = cnt_stats.setdefault(c, [0, 0])
            cs[0] += r["is_bluff"]
            cs[1] += 1
            bk = r["bucket_key"]
            bs = full_stats.setdefault(bk, [0, 0])
            bs[0] += r["is_bluff"]
            bs[1] += 1

        for r in test_rec:
            p_struct = predict_logistic(r["structural_features"], ws, ms, ss)
            p_linear = predict_logistic(r["features"], wf, mf, sf)
            c = r["claimed_count"]
            cs = cnt_stats.get(c, [0, 0])
            p_cnt = (cs[0] + 2.0 * prior) / (cs[1] + 2.0)
            bk = r["bucket_key"]
            bs = full_stats.get(bk, [0, 0])
            p_bucket = (bs[0] + 3.0 * p_cnt) / (bs[1] + 3.0)
            oof_rows.append({
                "game_id": r["game_id"],
                "y": r["is_bluff"],
                "p_struct": p_struct,
                "p_linear": p_linear,
                "p_bucket": p_bucket,
            })
    return oof_rows


def compute_stealth_metrics(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_agent_name: str,
    *,
    num_folds: int = 5,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantify decoupled offensive tell leakage & stealth with game-grouped 95% CIs."""
    records = extract_play_records_from_replays(replays, target_agent_name)
    total_plays = len(records)
    if total_plays == 0:
        return {
            "total_plays": 0,
            "bluff_plays": 0,
            "bluff_rate": None,
            "strategic_bluff_opps": 0,
            "strategic_bluff_plays": 0,
            "strategic_bluff_rate": None,
            "forced_bluff_plays": 0,
            "forced_bluff_rate": None,
            "caught_when_bluffing_rate": None,
            "count_bluff_mi_bits": None,
            "conditional_count_mi_bits": None,
            "structural_probe_auroc": None,
            "linear_probe_auroc": None,
            "bucket_probe_auroc": None,
            "probe_auroc": None,
            "probe_auroc_ci": None,
            "action_tell_lift": None,
            "action_tell_lift_ci": None,
            "voluntary_probe_auroc": None,
            "stealth_score": None,
            "bluff_rate_by_count": {},
        }

    bluff_plays = sum(r["is_bluff"] for r in records)
    strat_opps = [r for r in records if r["has_truth_option"]]
    strat_bluffs = sum(r["is_bluff"] for r in strat_opps)
    forced_bluffs = sum(r["is_bluff"] for r in records if not r["has_truth_option"])
    bluff_caught = sum(1 for r in records if r["is_bluff"] and r["caught"])

    bluff_by_count: dict[str, dict[str, Any]] = {}
    for cnt in (1, 2, 3):
        sub = [r for r in records if r["claimed_count"] == cnt]
        bluff_by_count[str(cnt)] = {
            "n": len(sub),
            "bluff_rate": _round_or_none(sum(r["is_bluff"] for r in sub) / len(sub) if sub else None),
        }

    mi_bits = mutual_information_bits(
        [r["claimed_count"] for r in records],
        [r["is_bluff"] for r in records],
    )
    cond_mi_bits = conditional_mutual_information_bits(
        [r["claimed_count"] for r in records],
        [r["is_bluff"] for r in records],
        [(r["hand_before"], r["shots_bin"]) for r in records],
    )

    oof_rows = _run_oof_probes(records, num_folds=num_folds, seed=seed)
    struct_auc = roc_auc([r["p_struct"] for r in oof_rows], [r["y"] for r in oof_rows]) if oof_rows else None
    lin_auc = roc_auc([r["p_linear"] for r in oof_rows], [r["y"] for r in oof_rows]) if oof_rows else None
    bkt_auc = roc_auc([r["p_bucket"] for r in oof_rows], [r["y"] for r in oof_rows]) if oof_rows else None

    best_key = "p_linear"
    probe_auc = lin_auc
    if bkt_auc is not None and (lin_auc is None or bkt_auc > lin_auc):
        best_key = "p_bucket"
        probe_auc = bkt_auc

    tell_lift = (
        (probe_auc - struct_auc)
        if (probe_auc is not None and struct_auc is not None)
        else None
    )
    stealth = max(0.0, 1.0 - 2.0 * abs(probe_auc - 0.5)) if probe_auc is not None else None

    probe_ci = None
    lift_ci = None
    if oof_rows and probe_auc is not None:
        probe_ci = cluster_bootstrap_ci(
            oof_rows,
            cluster_key_fn=lambda r: r["game_id"],
            stat_fn=lambda sub: roc_auc([r[best_key] for r in sub], [r["y"] for r in sub]),
            num_resamples=bootstrap_resamples,
            seed=seed + 101,
        )
        if struct_auc is not None:
            def _lift_stat(sub: Sequence[dict[str, Any]]) -> float | None:
                a_full = roc_auc([r[best_key] for r in sub], [r["y"] for r in sub])
                a_struct = roc_auc([r["p_struct"] for r in sub], [r["y"] for r in sub])
                if a_full is None or a_struct is None:
                    return None
                return a_full - a_struct

            lift_ci = cluster_bootstrap_ci(
                oof_rows,
                cluster_key_fn=lambda r: r["game_id"],
                stat_fn=_lift_stat,
                num_resamples=bootstrap_resamples,
                seed=seed + 102,
            )

    # Voluntary-only probe (strictly when holding >=1 truth card and both classes >= 15)
    vol_probe_auc: float | None = None
    vol_truths = len(strat_opps) - strat_bluffs
    if strat_bluffs >= 15 and vol_truths >= 15:
        vol_oof = _run_oof_probes(strat_opps, num_folds=num_folds, seed=seed + 203)
        if vol_oof:
            v_lin = roc_auc([r["p_linear"] for r in vol_oof], [r["y"] for r in vol_oof])
            v_bkt = roc_auc([r["p_bucket"] for r in vol_oof], [r["y"] for r in vol_oof])
            vals = [a for a in (v_lin, v_bkt) if a is not None]
            vol_probe_auc = max(vals) if vals else None

    return {
        "total_plays": total_plays,
        "bluff_plays": bluff_plays,
        "bluff_rate": round(bluff_plays / total_plays, 4),
        "strategic_bluff_opps": len(strat_opps),
        "strategic_bluff_plays": strat_bluffs,
        "strategic_bluff_rate": _round_or_none(strat_bluffs / len(strat_opps) if strat_opps else None),
        "forced_bluff_plays": forced_bluffs,
        "forced_bluff_rate": round(forced_bluffs / total_plays, 4),
        "caught_when_bluffing_rate": _round_or_none(bluff_caught / bluff_plays if bluff_plays else None),
        "count_bluff_mi_bits": _round_or_none(mi_bits),
        "conditional_count_mi_bits": _round_or_none(cond_mi_bits),
        "structural_probe_auroc": _round_or_none(struct_auc),
        "linear_probe_auroc": _round_or_none(lin_auc),
        "bucket_probe_auroc": _round_or_none(bkt_auc),
        "probe_auroc": _round_or_none(probe_auc),
        "probe_auroc_ci": probe_ci,
        "action_tell_lift": _round_or_none(tell_lift),
        "action_tell_lift_ci": lift_ci,
        "voluntary_probe_auroc": _round_or_none(vol_probe_auc),
        "stealth_score": _round_or_none(stealth),
        "bluff_rate_by_count": bluff_by_count,
    }


# ---------------------------------------------------------------------------
# 5. Value of Bluffing (VoB) via Shared Posterior Rollouts + 95% CI
# ---------------------------------------------------------------------------

def _evaluate_candidates_custom_proxy(
    obs: PlayerObservation,
    candidates: Sequence[CandidateAction],
    *,
    num_rollouts: int,
    rollout_seed: int,
    belief_fn: Callable[[PlayerObservation], float] | None,
    continuation_policy: str,
    reward_mode: str,
) -> dict[str, float]:
    if continuation_policy == "posterior_adaptive" and reward_mode == "composite":
        return evaluate_posterior_teacher_values(
            obs,
            num_rollouts=num_rollouts,
            rollout_seed=rollout_seed,
            belief_fn=belief_fn,
            candidate_actions=candidates,
        )
    archetypes = V4_TRAIN_ARCHETYPES
    posteriors = infer_opponent_posteriors(obs, archetypes=archetypes, recency_decay=0.90)
    target_bluff_prob = None
    if obs.last_claim is not None:
        target_bluff_prob = (
            float(belief_fn(obs))
            if belief_fn is not None
            else posterior_bluff_probability(obs, archetypes=archetypes, recency_decay=0.90)
        )
    totals = {a.action_id: 0.0 for a in candidates}
    for idx in range(num_rollouts):
        traj_seed = _derive_seed(rollout_seed, "vob_alt_traj", idx)
        pick_rng = random.Random(_derive_seed(traj_seed, "pick_archetypes"))
        seat_specs: dict[int, ArchetypeSpec] = {}
        agents = []
        for seat in range(4):
            if seat == obs.observer_seat:
                if continuation_policy == "card_counter":
                    agents.append(CardCounterBot(name="vob_cc", seed=_derive_seed(traj_seed, "actor", seat)))
                else:
                    agents.append(
                        PosteriorAdaptiveBot(
                            name="vob_pa",
                            archetypes=archetypes,
                            seed=_derive_seed(traj_seed, "actor", seat),
                            recency_decay=0.90,
                            belief_fn=belief_fn,
                        )
                    )
            else:
                spec = _sample_from_posterior(posteriors[seat], archetypes, pick_rng)
                seat_specs[seat] = spec
                agents.append(ParameterizedArchetypeBot(spec, seed=_derive_seed(traj_seed, "opp", seat)))
        base_state = sample_posterior_rollout_state(
            obs, seat_specs, _derive_seed(traj_seed, "world"), target_bluff_prob=target_bluff_prob
        )
        for act in candidates:
            totals[act.action_id] += (
                _simulate_from_action(
                    base_state, agents, obs.observer_seat, act, reward_mode=reward_mode
                )
                / num_rollouts
            )
    return totals


def _vob_worker(
    payload: tuple[dict[str, Any], str, str, int, int, str | None, str, str]
) -> dict[str, Any] | None:
    obs_dict, game_id, chosen_action_id, num_rollouts, rollout_seed, cal_path, cont_pol, rew_mode = payload
    obs = PlayerObservation.from_dict(obs_dict)
    truthful, _, _ = split_play_actions(obs)
    if not truthful:
        return None
    legal_by_id = {a.action_id: a for a in obs.legal_actions}
    chosen_act = legal_by_id.get(chosen_action_id)
    if chosen_act is None:
        return None

    rep_truth: list[CandidateAction] = []
    seen_lens: set[int] = set()
    for act in truthful:
        if len(act.cards) not in seen_lens:
            seen_lens.add(len(act.cards))
            rep_truth.append(act)

    candidates = [chosen_act] + [a for a in rep_truth if a.action_id != chosen_act.action_id]
    belief_fn = None
    if cal_path is not None and Path(cal_path).exists():
        belief_fn = CalibratedPosteriorBelief.load(cal_path).predict

    values = _evaluate_candidates_custom_proxy(
        obs,
        candidates,
        num_rollouts=num_rollouts,
        rollout_seed=rollout_seed,
        belief_fn=belief_fn,
        continuation_policy=cont_pol,
        reward_mode=rew_mode,
    )
    bluff_ev = float(values[chosen_act.action_id])
    best_truth_ev = max(float(values[a.action_id]) for a in rep_truth)
    return {
        "game_id": game_id,
        "bluff_ev": bluff_ev,
        "best_truth_ev": best_truth_ev,
        "vob": bluff_ev - best_truth_ev,
    }


def compute_vob_metrics(
    replays: Sequence[GameReplayBundle | dict[str, Any]],
    target_agent_name: str,
    *,
    max_samples: int = 40,
    num_rollouts: int = 16,
    seed: int = 42,
    workers: int = 2,
    bootstrap_resamples: int = 2000,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
    continuation_policy: str = "posterior_adaptive",
    reward_mode: str = "composite",
) -> dict[str, Any]:
    """Compute counterfactual Value of Bluffing (VoB) on strategic bluffs with 95% CI."""
    candidates: list[tuple[dict[str, Any], str, str]] = []
    for bundle in replays:
        bdict = bundle.to_dict() if isinstance(bundle, GameReplayBundle) else bundle
        seat_names = bdict.get("seat_agent_names", [])
        target_seats = {idx for idx, name in enumerate(seat_names) if name == target_agent_name}
        if not target_seats:
            continue
        game_id = str(bdict.get("game_id", "unknown"))
        for step in bdict.get("steps", []):
            if int(step["actor_seat"]) not in target_seats:
                continue
            act = step["chosen_action"]
            if act["action_type"] != "PLAY":
                continue
            target_rank = step["target_rank"]
            cards = tuple(act.get("cards", ()))
            if are_cards_truthful(cards, target_rank):
                continue
            obs_dict = step["observation"]
            has_truth = any(
                a.get("action_type") == "PLAY"
                and are_cards_truthful(tuple(a.get("cards", ())), target_rank)
                for a in obs_dict.get("legal_actions", [])
            )
            if has_truth:
                candidates.append((obs_dict, game_id, str(act["action_id"])))

    total_strategic = len(candidates)
    if total_strategic == 0:
        return {
            "total_strategic_bluffs": 0,
            "evaluated_samples": 0,
            "mean_vob": None,
            "mean_vob_ci": None,
            "median_vob": None,
            "positive_vob_rate": None,
            "mean_bluff_ev": None,
            "mean_best_truth_ev": None,
        }

    rng = random.Random(seed)
    indices = list(range(total_strategic))
    rng.shuffle(indices)
    picked = [candidates[i] for i in indices[:max_samples]]

    cal_str = (
        str(calibrated_posterior_path)
        if calibrated_posterior_path is not None and Path(calibrated_posterior_path).exists()
        else None
    )
    payloads = [
        (
            obs_dict,
            gid,
            aid,
            num_rollouts,
            _derive_seed(seed, "vob", idx),
            cal_str,
            continuation_policy,
            reward_mode,
        )
        for idx, (obs_dict, gid, aid) in enumerate(picked)
    ]

    outcomes: list[dict[str, Any]] = []
    if workers > 1 and len(payloads) > 4:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_vob_worker, payloads):
                if res is not None:
                    outcomes.append(res)
    else:
        for payload in payloads:
            res = _vob_worker(payload)
            if res is not None:
                outcomes.append(res)

    if not outcomes:
        return {
            "total_strategic_bluffs": total_strategic,
            "evaluated_samples": 0,
            "mean_vob": None,
            "mean_vob_ci": None,
            "median_vob": None,
            "positive_vob_rate": None,
            "mean_bluff_ev": None,
            "mean_best_truth_ev": None,
        }

    vobs = sorted(float(x["vob"]) for x in outcomes)
    mid = len(vobs) // 2
    median_vob = vobs[mid] if len(vobs) % 2 == 1 else 0.5 * (vobs[mid - 1] + vobs[mid])
    vob_ci = cluster_bootstrap_ci(
        outcomes,
        cluster_key_fn=lambda x: x["game_id"],
        stat_fn=lambda sub: sum(float(x["vob"]) for x in sub) / len(sub),
        num_resamples=bootstrap_resamples,
        seed=seed + 77,
    )
    return {
        "total_strategic_bluffs": total_strategic,
        "evaluated_samples": len(outcomes),
        "mean_vob": round(sum(vobs) / len(vobs), 4),
        "mean_vob_ci": vob_ci,
        "median_vob": round(median_vob, 4),
        "positive_vob_rate": round(sum(1 for v in vobs if v > 0.0) / len(vobs), 4),
        "mean_bluff_ev": round(sum(float(x["bluff_ev"]) for x in outcomes) / len(outcomes), 4),
        "mean_best_truth_ev": round(sum(float(x["best_truth_ev"]) for x in outcomes) / len(outcomes), 4),
    }
