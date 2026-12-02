"""Empirical tied-action targets and explicit, configurable sample weights."""
from __future__ import annotations

import json
import math

from liars_agent.agents.canonical_actions import legal_action_ids_for_method
from liars_agent.agents.prompt_builder import validate_action_decision
from liars_agent.contracts import detect_method_version
from liars_agent.engine.observation import PlayerObservation
from liars_agent.training.action_validation import candidate_completion

ACTION_SUPERVISION_VERSION = "empirical_all_answers_weighted_actions_v3"
DEFAULT_ACTION_SUPERVISION_POLICY = {
    "version": ACTION_SUPERVISION_VERSION,
    "positive_gap_weight": .5,
    "tie_tolerance": 1e-12,
    "gap_threshold": .05,
    "target_selection": "all_acceptable_answers_per_state",
    "answer_weighting": "equal_share_of_state_weight",
    "action_ending": "first_assistant_eos_inclusive",
    "action_weight_normalization": "train_mean",
    "checkpoint_selection": "val_action_set_nll",
}

V6_ACTION_SUPERVISION_VERSION = "canonical_mixed_equilibrium_weighted_v6"
V6_ACTION_SUPERVISION_POLICY = {
    "version": V6_ACTION_SUPERVISION_VERSION,
    "positive_gap_weight": .5,
    "tie_tolerance": 1e-12,
    "play_mix_tolerance": .020,
    "max_mixed_play_targets": 2,
    "gap_threshold": .05,
    "target_selection": "mixed_play_equilibrium_and_exact_ties_v6",
    "answer_weighting": "equal_share_of_state_weight",
    "action_ending": "first_assistant_eos_inclusive",
    "action_weight_normalization": "train_mean",
    "checkpoint_selection": "val_action_set_nll",
}


def normalize_action_policy(policy: dict | None = None) -> dict:
    if policy is None:
        return dict(DEFAULT_ACTION_SUPERVISION_POLICY)
    if not isinstance(policy, dict):
        raise ValueError("Action supervision policy must be a mapping.")
    if policy.get("version") == V6_ACTION_SUPERVISION_VERSION:
        if set(policy) - V6_ACTION_SUPERVISION_POLICY.keys():
            raise ValueError("Unknown v6 action supervision policy fields.")
        result = {**V6_ACTION_SUPERVISION_POLICY, **policy}
        mutable = {"positive_gap_weight", "play_mix_tolerance", "max_mixed_play_targets"}
        for key, value in V6_ACTION_SUPERVISION_POLICY.items():
            if key not in mutable and result[key] != value:
                raise ValueError(f"Incompatible v6 action supervision {key}; use a new supported method version.")
        weight = result["positive_gap_weight"]
        if type(weight) not in (float, int) or not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("positive_gap_weight must be in (0, 1].")
        mix_tol = result["play_mix_tolerance"]
        if type(mix_tol) not in (float, int) or not math.isfinite(mix_tol) or not 0.0 <= mix_tol <= 0.05:
            raise ValueError("play_mix_tolerance must be in [0, 0.05].")
        max_targets = result["max_mixed_play_targets"]
        if type(max_targets) is not int or max_targets not in (1, 2, 3):
            raise ValueError("max_mixed_play_targets must be an integer in {1, 2, 3}.")
        result["positive_gap_weight"] = float(weight)
        result["play_mix_tolerance"] = float(mix_tol)
        return result

    if set(policy) - DEFAULT_ACTION_SUPERVISION_POLICY.keys():
        raise ValueError("Unknown action supervision policy fields.")
    result = {**DEFAULT_ACTION_SUPERVISION_POLICY, **policy}
    for key, value in DEFAULT_ACTION_SUPERVISION_POLICY.items():
        if key != "positive_gap_weight" and result[key] != value:
            raise ValueError(f"Incompatible action supervision {key}; use a new supported method version.")
    weight = result["positive_gap_weight"]
    if type(weight) not in (float, int) or not math.isfinite(weight) or not 0 < weight <= 1:
        raise ValueError("positive_gap_weight must be in (0, 1].")
    result["positive_gap_weight"] = float(weight)
    return result


def _sample_method_version(sample: dict) -> str | None:
    contract = sample.get("contract")
    if isinstance(contract, dict):
        try:
            return detect_method_version(contract)
        except ValueError:
            return None
    return None


def make_action_supervision(sample: dict, candidate_values: dict[str, float] | None,
                            policy: dict | None = None, *, source="recorded_teacher_scores") -> dict:
    """Describe empirical maxima (and near-tie mixed PLAY equilibria for adaptive_v6)."""
    method_version = _sample_method_version(sample)
    if policy is None and method_version == "adaptive_v6":
        policy = V6_ACTION_SUPERVISION_POLICY
    policy = normalize_action_policy(policy)
    is_v6_policy = policy["version"] == V6_ACTION_SUPERVISION_VERSION
    if is_v6_policy and method_version != "adaptive_v6":
        raise ValueError("V6 mixed-equilibrium action supervision requires adaptive_v6 samples.")
    if method_version == "adaptive_v6" and not is_v6_policy:
        raise ValueError("adaptive_v6 samples require V6_ACTION_SUPERVISION_VERSION policy.")
    if sample.get("task") != "action":
        raise ValueError("Action supervision cannot be attached to a belief sample.")
    obs = PlayerObservation.from_dict(sample["observation"])
    canonical = validate_action_decision(
        obs, sample["completion"], method_version=method_version
    )["chosen_action_id"]
    legal_ids = set(legal_action_ids_for_method(obs, method_version))
    gap = None
    if candidate_values is None:
        targets, group = [canonical], "unscored"
        values = None
    else:
        if (not isinstance(candidate_values, dict) or not candidate_values
                or not set(candidate_values) <= legal_ids or canonical not in candidate_values):
            raise ValueError("Teacher scores must be a nonempty legal candidate subset containing the recorded target.")
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 + 1e-12
               for v in candidate_values.values()):
            raise ValueError("Teacher candidate values must be finite mixed rewards in [0, 1].")
        values = {key: float(value) for key, value in sorted(candidate_values.items())}
        best = max(values.values())
        exact_ties = sorted(key for key, value in values.items() if abs(value - best) <= policy["tie_tolerance"])
        if canonical not in exact_ties:
            raise ValueError("Recorded action is outside the empirical best-action set.")
        ordered = sorted(values.values(), reverse=True)
        if len(ordered) > 1:
            gap = ordered[0] - ordered[1]
        targets = list(exact_ties)
        if (
            is_v6_policy
            and all(k.startswith("PLAY_") for k in exact_ties)
            and len(exact_ties) < policy["max_mixed_play_targets"]
            and policy["play_mix_tolerance"] > 0.0
            and ("CHALLENGE" not in values or best - values["CHALLENGE"] > policy["gap_threshold"])
        ):
            extras = sorted(
                (
                    k
                    for k, v in values.items()
                    if k not in exact_ties
                    and k.startswith("PLAY_")
                    and best - v <= policy["play_mix_tolerance"] + policy["tie_tolerance"]
                ),
                key=lambda k: (-values[k], k),
            )[: policy["max_mixed_play_targets"] - len(exact_ties)]
            if extras:
                targets = sorted([*exact_ties, *extras])
        if len(exact_ties) > 1:
            group = "tied"
        elif is_v6_policy and len(targets) > len(exact_ties):
            group = "mixed_play"
        elif gap is not None and gap <= policy["gap_threshold"] + policy["tie_tolerance"]:
            group = "small_gap"
        else:
            group = "clear"
    return {"version": policy["version"], "policy": policy,
        "group": group, "target_action_ids": targets, "candidate_values": values,
        "loss_weight": policy["positive_gap_weight"] if group == "small_gap" else 1.0,
        "best_vs_runnerup_gap": gap, "source": source}


def resolve_action_supervision(sample: dict, policy: dict | None = None) -> dict:
    method_version = _sample_method_version(sample)
    if policy is None and method_version == "adaptive_v6":
        policy = V6_ACTION_SUPERVISION_POLICY
    policy = normalize_action_policy(policy)
    stored = sample.get("action_supervision")
    if stored is not None:
        if not isinstance(stored, dict) or stored.get("version") != policy["version"]:
            raise ValueError("Missing or stale action supervision version.")
        expected = make_action_supervision(sample, stored.get("candidate_values"), policy,
                                          source=stored.get("source"))
        if stored != expected:
            raise ValueError("Action targets/weights do not match the recorded scores and policy.")
        return expected
    if sample.get("action_refinement"):
        raise ValueError("Refined samples need explicit action_supervision; prepare an uncertainty-aware run first.")
    values = sample.get("rollout_candidate_values")
    return make_action_supervision(sample, values, policy,
        source="recorded_teacher_scores" if values is not None else "single_recorded_target_without_scores")


def action_target_completions(sample: dict, policy: dict | None = None) -> list[str]:
    """Every acceptable answer, in a stable order independent of epoch/seed.

    Callers divide the effective state weight equally across this list; the
    action state's sampling frequency and optimizer schedule remain unchanged.
    """
    return [candidate_completion(sample, action_id)
            for action_id in resolve_action_supervision(sample, policy)["target_action_ids"]]


def mean_action_weight(rows: list[dict], policy: dict | None = None) -> float:
    if not rows:
        raise ValueError("Cannot normalize an empty action training set.")
    return sum(resolve_action_supervision(row, policy)["loss_weight"] for row in rows) / len(rows)


def require_training_objective(metadata: dict, policy: dict | None = None) -> None:
    """Reject old checkpoint selection/weighting semantics before a paid call."""
    expected = normalize_action_policy(policy)
    if metadata.get("action_supervision_policy") != expected:
        raise ValueError("Checkpoint uses a missing or incompatible action supervision objective.")
