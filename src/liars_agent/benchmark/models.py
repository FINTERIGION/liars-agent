"""Local benchmark model registry and unified decision interface.

Designed so Step 1 runs zero-API local baselines cleanly while Step 2 can plug
remote LLM / Tinker adapters into the exact same `BenchmarkDecision` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.classifier_bot import SmallClassifierBot
from liars_agent.agents.rule_bots import create_rule_agent
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.types import CandidateAction
from liars_agent.training.adaptive_opponents import (
    ARCHETYPE_BY_ID,
    ParameterizedArchetypeBot,
    V4_TRAIN_ARCHETYPES,
    V5_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBot,
    PosteriorAdaptiveBotV5,
)
from liars_agent.benchmark.probes import DEFAULT_CALIBRATED_POSTERIOR_PATH

DEFAULT_CLASSIFIER_WEIGHTS_PATH = Path("results/adaptive_v4_20261124/models/small_classifier_weights.json")

RULE_BOT_ALIASES = frozenset({
    "honest_conservative",
    "aggressive_bluffer",
    "card_counter",
    "paranoid_hunter",
    "chameleon_adaptive",
})


@dataclass(frozen=True)
class BenchmarkDecision:
    """Normalized single-step decision record returned by any benchmarked model."""

    action: CandidateAction
    belief_bluff_prob: float | None
    belief_source: str
    fallback_used: bool = False


def decide_with_agent(agent: BaseAgent, obs: PlayerObservation) -> BenchmarkDecision:
    """Invoke a BaseAgent on a single observation and normalize its decision."""
    action, record = agent.select_action(obs)
    belief = record.belief_bluff_prob
    if obs.last_claim is not None and belief is None:
        # Fallback if a bot omits belief on forced/unusual paths
        belief = 0.5
    if belief is not None:
        belief = min(1.0, max(0.0, float(belief)))
    return BenchmarkDecision(
        action=action,
        belief_bluff_prob=belief,
        belief_source=str(record.belief_source or "unknown"),
        fallback_used=bool(record.was_fallback),
    )


def list_supported_local_models() -> list[str]:
    """Return sorted list of built-in zero-API model identifiers."""
    names = set(RULE_BOT_ALIASES) | set(ARCHETYPE_BY_ID.keys()) | {
        "small_classifier",
        "posterior_adaptive",
        "posterior_adaptive_v5",
    }
    return sorted(names)


def build_local_agent_factory(
    model_id: str,
    *,
    classifier_weights_path: str | Path | None = DEFAULT_CLASSIFIER_WEIGHTS_PATH,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
    posterior_recency_decay: float = 0.90,
) -> Callable[[int], BaseAgent]:
    """Return a seed -> BaseAgent factory for a supported local benchmark model."""
    key = model_id.strip()

    if key == "small_classifier":
        w_path = Path(classifier_weights_path) if classifier_weights_path is not None else None
        if w_path is not None and w_path.exists():
            template = SmallClassifierBot.load_weights(w_path, name="small_classifier")
            weights = list(template.bluff_weights)
            cutoff = float(template.challenge_prob_cutoff)
            return lambda _seed: SmallClassifierBot(
                name="small_classifier",
                bluff_weights=list(weights),
                challenge_prob_cutoff=cutoff,
            )
        return lambda _seed: SmallClassifierBot(name="small_classifier")

    if key == "posterior_adaptive":
        c_path = Path(calibrated_posterior_path) if calibrated_posterior_path is not None else None
        belief_fn = None
        eff_decay = posterior_recency_decay
        if c_path is not None and c_path.exists():
            cal = CalibratedPosteriorBelief.load(c_path)
            belief_fn = cal.predict
            eff_decay = cal.recency_decay
        return lambda seed: PosteriorAdaptiveBot(
            name="posterior_adaptive",
            archetypes=V4_TRAIN_ARCHETYPES,
            seed=seed,
            recency_decay=eff_decay,
            belief_fn=belief_fn,
            mix_play_style=True,
        )

    if key == "posterior_adaptive_v5":
        c_path = Path(calibrated_posterior_path) if calibrated_posterior_path is not None else None
        belief_fn = None
        eff_decay = 0.75
        eff_rw = True
        archetypes = V5_TRAIN_ARCHETYPES
        if c_path is not None and c_path.exists():
            try:
                cal = CalibratedPosteriorBelief.load(c_path, method_version="adaptive_v5")
                belief_fn = cal.predict
                eff_decay = cal.recency_decay
                eff_rw = cal.recency_weighted_shrinkage
                archetypes = cal.archetypes
            except ValueError:
                pass
        return lambda seed: PosteriorAdaptiveBotV5(
            name="posterior_adaptive_v5",
            archetypes=archetypes,
            seed=seed,
            recency_decay=eff_decay,
            recency_weighted_shrinkage=eff_rw,
            belief_fn=belief_fn,
            mix_play_style=True,
        )

    if key in ARCHETYPE_BY_ID:
        spec = ARCHETYPE_BY_ID[key]
        return lambda seed: ParameterizedArchetypeBot(spec, seed=seed, name=key)

    if key in RULE_BOT_ALIASES:
        return lambda seed: create_rule_agent(key, name=key, seed=seed)

    raise ValueError(
        f"Unknown local benchmark model '{model_id}'. "
        f"Supported: {', '.join(list_supported_local_models())}"
    )
