# src/llmcore/context/__init__.py
"""
Adaptive Context Synthesis module for llmcore.

Provides the infrastructure for dynamically reconstructing optimal
context for each agent iteration.  The five context source tiers:

    1. **Core Context** (priority 100): Goals, escalations, constraints.
    2. **Recent Context** (priority 80): Conversation turns, tool results.
    3. **Semantic Context** (priority 60): RAG-retrieved knowledge.
    4. **Episodic Context** (priority 40): Past learnings, failure patterns.
    5. **Skill Context** (varies): On-demand SKILL.md files.

Example::

    from llmcore.context import ContextSynthesizer
    from llmcore.context.sources import (
        GoalContextSource,
        RecentContextSource,
        SemanticContextSource,
    )

    synthesizer = ContextSynthesizer(max_tokens=100_000)
    synthesizer.add_source("goals", GoalContextSource(goal_manager), priority=100)
    synthesizer.add_source("recent", RecentContextSource(max_turns=20), priority=80)

    context = await synthesizer.synthesize(current_task=my_goal)
    # context.content -> assembled string
    # context.utilization -> 0.0-1.0

References:
    - UNIFIED_ECOSYSTEM_SPECIFICATION.md §12 (Adaptive Context Synthesis)
    - UNIFIED_ECOSYSTEM_SPECIFICATION.md §13 (Skill Loading System)
"""

from .budgeting import (
    ContextBudget,
    ContextReserves,
    ContextWindowEvidence,
    RenderedChatTokenCount,
    RenderedChatWindow,
    build_context_budget,
    estimate_tool_schema_tokens,
    should_compress_prompt,
)
from .compression import (
    CompressionResult,
    CompressionStrategy,
    ContextCompressor,
    ObjectiveAwareLLMSummarizer,
    SummaryObjective,
)
from .guidance import MAX_REQUEST_GUIDANCE_BYTES
from .history_handoff import HistoryHandoff, ToolResultProjection, history_handoff_digest
from .messages import sanitize_tool_message_pairs

# Prioritization (Phase 3)
from .prioritization import (
    ContentPrioritizer,
    PriorityWeights,
    ScoredChunk,
)
from .recovery import (
    ChatInputRejection,
    ContextRecovery,
    ContextRequestRejected,
    ContextRetryRefused,
    ImageLimitRejection,
    ImageRequestLimits,
    LocalInputLimitRejection,
)
from .synthesis import (
    ContextChunk,
    ContextSource,
    ContextSynthesizer,
    EstimateCounter,
    SynthesizedContext,
    TiktokenCounter,
    TokenCounter,
)

__all__ = [
    "MAX_REQUEST_GUIDANCE_BYTES",
    "ChatInputRejection",
    "CompressionResult",
    "CompressionStrategy",
    "ContentPrioritizer",
    "ContextBudget",
    "ContextReserves",
    "ContextWindowEvidence",
    "ContextChunk",
    "ContextCompressor",
    "ContextRecovery",
    "ContextRequestRejected",
    "ContextRetryRefused",
    "ContextSource",
    "ContextSynthesizer",
    "RenderedChatTokenCount",
    "RenderedChatWindow",
    "EstimateCounter",
    "HistoryHandoff",
    "ImageLimitRejection",
    "ImageRequestLimits",
    "LocalInputLimitRejection",
    "ObjectiveAwareLLMSummarizer",
    "PriorityWeights",
    "ScoredChunk",
    "SummaryObjective",
    "SynthesizedContext",
    "TiktokenCounter",
    "TokenCounter",
    "ToolResultProjection",
    "build_context_budget",
    "estimate_tool_schema_tokens",
    "history_handoff_digest",
    "sanitize_tool_message_pairs",
    "should_compress_prompt",
]
