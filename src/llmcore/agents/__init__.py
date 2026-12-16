# src/llmcore/agents/__init__.py
"""
Darwin Layer 2 - Enhanced Agent System.

This package provides comprehensive agent management with the enhanced
cognitive cycle, persona system, and prompt library.

Key Components:
    - AgentManager: Original agent manager (preserved for backward compatibility)
    - EnhancedAgentManager: Darwin Layer 2 agent with 8-phase cognitive cycle
    - SingleAgentMode: Autonomous single-agent execution
    - CognitiveCycle: 8-phase reasoning system
    - PersonaManager: Agent personality customization
    - PromptRegistry: Centralized prompt management
    - CognitiveMemoryIntegrator: Enhanced memory integration

Example - Original (Still Works):
    >>> from llmcore.agents import AgentManager
    >>> manager = AgentManager(provider_manager, memory_manager, storage_manager)
    >>> result = await manager.run_agent_loop(task=task)

Example - Enhanced (New):
    >>> from llmcore.agents import EnhancedAgentManager, AgentMode
    >>> manager = EnhancedAgentManager(...)
    >>> result = await manager.run(
    ...     goal="Calculate factorial of 10",
    ...     mode=AgentMode.SINGLE
    ... )

References:
    - Technical Spec: Darwin Layer 2 (Sections 5.1-5.7)
    - Implementation Dossiers: Steps 2.1-2.11
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING, Any

# isort: off
if TYPE_CHECKING:
    from .cognitive import (
        act_phase as act_phase,
        ActInput as ActInput,
        ActOutput as ActOutput,
        classify_goal as classify_goal,
        CognitiveCycle as CognitiveCycle,
        CognitivePhase as CognitivePhase,
        ConfidenceLevel as ConfidenceLevel,
        CycleIteration as CycleIteration,
        EnhancedAgentState as EnhancedAgentState,
        ExecutionStrategy as ExecutionStrategy,
        GoalClassification as GoalClassification,
        GoalClassifier as GoalClassifier,
        GoalComplexity as GoalComplexity,
        GoalIntent as GoalIntent,
        is_trivial_goal as is_trivial_goal,
        IterationStatus as IterationStatus,
        ModelTier as ModelTier,
        needs_clarification as needs_clarification,
        observe_phase as observe_phase,
        ObserveInput as ObserveInput,
        ObserveOutput as ObserveOutput,
        perceive_phase as perceive_phase,
        PerceiveInput as PerceiveInput,
        PerceiveOutput as PerceiveOutput,
        plan_phase as plan_phase,
        PlanInput as PlanInput,
        PlanOutput as PlanOutput,
        PlanStepSpec as PlanStepSpec,
        reflect_phase as reflect_phase,
        ReflectInput as ReflectInput,
        ReflectOutput as ReflectOutput,
        think_phase as think_phase,
        ThinkInput as ThinkInput,
        ThinkOutput as ThinkOutput,
        update_phase as update_phase,
        UpdateInput as UpdateInput,
        UpdateOutput as UpdateOutput,
        validate_phase as validate_phase,
        ValidateInput as ValidateInput,
        ValidateOutput as ValidateOutput,
        ValidationResult as ValidationResult,
    )
    from .context import (
        FilterStats as FilterStats,
        RAGContextFilter as RAGContextFilter,
        RAGResult as RAGResult,
    )
    from .manager import (
        AgentManager as AgentManager,
        AgentMode as AgentMode,
        EnhancedAgentManager as EnhancedAgentManager,
    )
    from .memory import CognitiveMemoryIntegrator as CognitiveMemoryIntegrator
    from .observability_factory import (
        create_event_logger_simple as create_event_logger_simple,
        create_observability_from_config as create_observability_from_config,
        ObservabilityComponents as ObservabilityComponents,
    )
    from .persona import (
        AgentPersona as AgentPersona,
        CommunicationPreferences as CommunicationPreferences,
        CommunicationStyle as CommunicationStyle,
        DecisionMakingPreferences as DecisionMakingPreferences,
        PersonalityTrait as PersonalityTrait,
        PersonaManager as PersonaManager,
        PersonaTrait as PersonaTrait,
        PlanningDepth as PlanningDepth,
        PromptModifications as PromptModifications,
        RiskTolerance as RiskTolerance,
    )
    from .prompts import (
        PromptComposer as PromptComposer,
        PromptRegistry as PromptRegistry,
        PromptTemplate as PromptTemplate,
        PromptVersion as PromptVersion,
        TemplateLoader as TemplateLoader,
    )
    from .resilience import (
        AgentCircuitBreaker as AgentCircuitBreaker,
        CircuitBreakerConfig as CircuitBreakerConfig,
        CircuitBreakerResult as CircuitBreakerResult,
        CircuitState as CircuitState,
        create_circuit_breaker as create_circuit_breaker,
        TripReason as TripReason,
    )
    from .routing import (
        Capability as Capability,
        CapabilityChecker as CapabilityChecker,
        CapabilityIssue as CapabilityIssue,
        CompatibilityResult as CompatibilityResult,
        IssueSeverity as IssueSeverity,
    )
    from .sandbox import (
        clear_active_sandbox as clear_active_sandbox,
        create_registry_config as create_registry_config,
        DockerSandboxProvider as DockerSandboxProvider,
        EphemeralResourceManager as EphemeralResourceManager,
        ExecutionResult as ExecutionResult,
        FileInfo as FileInfo,
        get_active_sandbox as get_active_sandbox,
        load_sandbox_config as load_sandbox_config,
        OutputTracker as OutputTracker,
        SANDBOX_TOOL_IMPLEMENTATIONS as SANDBOX_TOOL_IMPLEMENTATIONS,
        SANDBOX_TOOL_SCHEMAS as SANDBOX_TOOL_SCHEMAS,
        SandboxAccessDenied as SandboxAccessDenied,
        SandboxAccessLevel as SandboxAccessLevel,
        SandboxCleanupError as SandboxCleanupError,
        SandboxConfig as SandboxConfig,
        SandboxConnectionError as SandboxConnectionError,
        SandboxError as SandboxError,
        SandboxExecutionError as SandboxExecutionError,
        SandboxInitializationError as SandboxInitializationError,
        SandboxMode as SandboxMode,
        SandboxProvider as SandboxProvider,
        SandboxRegistry as SandboxRegistry,
        SandboxRegistryConfig as SandboxRegistryConfig,
        SandboxResourceError as SandboxResourceError,
        SandboxStatus as SandboxStatus,
        SandboxTimeoutError as SandboxTimeoutError,
        set_active_sandbox as set_active_sandbox,
        VMSandboxProvider as VMSandboxProvider,
    )
    from .sandbox_integration import (
        get_sandbox_tool_definitions as get_sandbox_tool_definitions,
        register_sandbox_tools as register_sandbox_tools,
        SandboxAgentMixin as SandboxAgentMixin,
        SandboxContext as SandboxContext,
        SandboxIntegration as SandboxIntegration,
    )
    from .single_agent import (
        AgentResult as AgentResult,
        IterationUpdate as IterationUpdate,
        SingleAgentMode as SingleAgentMode,
    )
    from .tools import ToolManager as ToolManager
# isort: on

# Importing a subpackage such as prompts does not need the Darwin manager.
_EXPORT_MODULES = {
    "AgentManager": ".manager",
    "ToolManager": ".tools",
    "EnhancedAgentManager": ".manager",
    "AgentMode": ".manager",
    "SingleAgentMode": ".single_agent",
    "AgentResult": ".single_agent",
    "IterationUpdate": ".single_agent",
    "CognitiveCycle": ".cognitive",
    "EnhancedAgentState": ".cognitive",
    "CognitivePhase": ".cognitive",
    "IterationStatus": ".cognitive",
    "ValidationResult": ".cognitive",
    "ConfidenceLevel": ".cognitive",
    "CycleIteration": ".cognitive",
    "perceive_phase": ".cognitive",
    "plan_phase": ".cognitive",
    "think_phase": ".cognitive",
    "validate_phase": ".cognitive",
    "act_phase": ".cognitive",
    "observe_phase": ".cognitive",
    "reflect_phase": ".cognitive",
    "update_phase": ".cognitive",
    "PerceiveInput": ".cognitive",
    "PerceiveOutput": ".cognitive",
    "PlanInput": ".cognitive",
    "PlanOutput": ".cognitive",
    "PlanStepSpec": ".cognitive",
    "ThinkInput": ".cognitive",
    "ThinkOutput": ".cognitive",
    "ValidateInput": ".cognitive",
    "ValidateOutput": ".cognitive",
    "ActInput": ".cognitive",
    "ActOutput": ".cognitive",
    "ObserveInput": ".cognitive",
    "ObserveOutput": ".cognitive",
    "ReflectInput": ".cognitive",
    "ReflectOutput": ".cognitive",
    "UpdateInput": ".cognitive",
    "UpdateOutput": ".cognitive",
    "GoalClassifier": ".cognitive",
    "GoalClassification": ".cognitive",
    "GoalComplexity": ".cognitive",
    "GoalIntent": ".cognitive",
    "ExecutionStrategy": ".cognitive",
    "ModelTier": ".cognitive",
    "classify_goal": ".cognitive",
    "is_trivial_goal": ".cognitive",
    "needs_clarification": ".cognitive",
    "AgentCircuitBreaker": ".resilience",
    "CircuitBreakerConfig": ".resilience",
    "CircuitBreakerResult": ".resilience",
    "CircuitState": ".resilience",
    "TripReason": ".resilience",
    "create_circuit_breaker": ".resilience",
    "RAGContextFilter": ".context",
    "RAGResult": ".context",
    "FilterStats": ".context",
    "Capability": ".routing",
    "CapabilityChecker": ".routing",
    "CapabilityIssue": ".routing",
    "CompatibilityResult": ".routing",
    "IssueSeverity": ".routing",
    "PersonaManager": ".persona",
    "AgentPersona": ".persona",
    "PersonalityTrait": ".persona",
    "CommunicationStyle": ".persona",
    "RiskTolerance": ".persona",
    "PlanningDepth": ".persona",
    "PersonaTrait": ".persona",
    "CommunicationPreferences": ".persona",
    "DecisionMakingPreferences": ".persona",
    "PromptModifications": ".persona",
    "PromptRegistry": ".prompts",
    "PromptTemplate": ".prompts",
    "PromptVersion": ".prompts",
    "PromptComposer": ".prompts",
    "TemplateLoader": ".prompts",
    "CognitiveMemoryIntegrator": ".memory",
    "SandboxRegistry": ".sandbox",
    "SandboxRegistryConfig": ".sandbox",
    "SandboxConfig": ".sandbox",
    "SandboxProvider": ".sandbox",
    "SandboxMode": ".sandbox",
    "SandboxAccessLevel": ".sandbox",
    "SandboxStatus": ".sandbox",
    "ExecutionResult": ".sandbox",
    "FileInfo": ".sandbox",
    "DockerSandboxProvider": ".sandbox",
    "VMSandboxProvider": ".sandbox",
    "EphemeralResourceManager": ".sandbox",
    "OutputTracker": ".sandbox",
    "load_sandbox_config": ".sandbox",
    "create_registry_config": ".sandbox",
    "SandboxError": ".sandbox",
    "SandboxInitializationError": ".sandbox",
    "SandboxExecutionError": ".sandbox",
    "SandboxTimeoutError": ".sandbox",
    "SandboxAccessDenied": ".sandbox",
    "SandboxResourceError": ".sandbox",
    "SandboxConnectionError": ".sandbox",
    "SandboxCleanupError": ".sandbox",
    "set_active_sandbox": ".sandbox",
    "clear_active_sandbox": ".sandbox",
    "get_active_sandbox": ".sandbox",
    "SANDBOX_TOOL_IMPLEMENTATIONS": ".sandbox",
    "SANDBOX_TOOL_SCHEMAS": ".sandbox",
    "SandboxIntegration": ".sandbox_integration",
    "SandboxContext": ".sandbox_integration",
    "SandboxAgentMixin": ".sandbox_integration",
    "register_sandbox_tools": ".sandbox_integration",
    "get_sandbox_tool_definitions": ".sandbox_integration",
    "ObservabilityComponents": ".observability_factory",
    "create_observability_from_config": ".observability_factory",
    "create_event_logger_simple": ".observability_factory",
}
__all__ = list(_EXPORT_MODULES)


__version__ = "0.27.0"  # Phase 1: Foundation (Bug Fixes + Infrastructure)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(_import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
