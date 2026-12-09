"""Host-native web retrieval and source evidence."""

from .api import (
    REPORT_SECTIONS,
    CitationRecheck,
    ReportApproval,
    ReportPage,
    ReportSection,
    ResearchClient,
    RevalidatedSource,
    SourceEvidence,
)
from .claims import ClaimCheck, ClaimDraft, ClaimEvidence, EntityBinding
from .fetch import FetchBroker
from .ledger import JobProgress, SearchBinding, TaskSpec
from .policy import FetchPolicy
from .reporting import render_report_markdown
from .store import SnapshotStore, StoredSnapshot
from .types import (
    Extraction,
    FetchRequest,
    PassageAnchor,
    PassagePage,
    Snapshot,
    SourceRevalidation,
)

__all__ = [
    "REPORT_SECTIONS",
    "CitationRecheck",
    "ClaimCheck",
    "ClaimDraft",
    "ClaimEvidence",
    "EntityBinding",
    "Extraction",
    "FetchBroker",
    "FetchPolicy",
    "FetchRequest",
    "JobProgress",
    "PassageAnchor",
    "PassagePage",
    "ReportApproval",
    "ReportPage",
    "ReportSection",
    "ResearchClient",
    "RevalidatedSource",
    "SearchBinding",
    "Snapshot",
    "SnapshotStore",
    "SourceEvidence",
    "SourceRevalidation",
    "StoredSnapshot",
    "TaskSpec",
    "render_report_markdown",
]
