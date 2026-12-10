# src/llmcore/agents/routing/__init__.py
"""
Capability checking for agents, and a standalone model-selection helper.

``CapabilityChecker`` is used by the agent loop: it checks before a run that
the chosen model supports what the run needs (tools, vision).

``ModelRouter`` is NOT the routing that llmcore applies. No agent loop calls
it and it reads no configuration. The model for ``chat()`` and for an agent's
model calls is chosen by :mod:`llmcore.routing` from the ``[routing]``
section. ``ModelRouter`` is a helper a host may call for a suggestion from a
three-tier table (FAST/BALANCED/CAPABLE) built from the bundled model cards.

Usage:
    from llmcore.agents.routing import ModelRouter, CapabilityChecker

    router = ModelRouter()
    selection = router.select_model(
        complexity=GoalComplexity.SIMPLE,
        context=RoutingContext(estimated_tokens=1000)
    )
    print(f"Selected: {selection.model} (tier={selection.tier})")
"""

from .capability_checker import (
    Capability,
    CapabilityChecker,
    CapabilityIssue,
    CompatibilityResult,
    IssueSeverity,
)
from .model_router import (
    # Registry
    DEFAULT_MODELS,
    ModelCapability,
    ModelFallbackChain,
    # Data models
    ModelInfo,
    # Router
    ModelRouter,
    ModelSelection,
    # Enums
    ModelTier,
    RoutingContext,
    TierConfig,
    # Convenience
    get_default_router,
    select_model_for_complexity,
)

__all__ = [
    # Capability checker
    "Capability",
    "CapabilityChecker",
    "CapabilityIssue",
    "CompatibilityResult",
    "IssueSeverity",
    # Model router enums
    "ModelTier",
    "ModelCapability",
    # Model router data models
    "ModelInfo",
    "TierConfig",
    "ModelSelection",
    "RoutingContext",
    # Model router classes
    "ModelRouter",
    "ModelFallbackChain",
    # Registry
    "DEFAULT_MODELS",
    # Convenience functions
    "get_default_router",
    "select_model_for_complexity",
]
