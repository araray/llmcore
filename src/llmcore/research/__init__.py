"""Host-native web retrieval and source evidence."""

from .api import ResearchClient, SourceEvidence
from .claims import ClaimCheck, ClaimDraft, EntityBinding
from .fetch import FetchBroker
from .ledger import SearchBinding, TaskSpec
from .policy import FetchPolicy
from .store import SnapshotStore, StoredSnapshot
from .types import Extraction, FetchRequest, PassageAnchor, Snapshot

__all__ = [
    "ClaimCheck",
    "ClaimDraft",
    "EntityBinding",
    "Extraction",
    "FetchBroker",
    "FetchPolicy",
    "FetchRequest",
    "PassageAnchor",
    "ResearchClient",
    "SearchBinding",
    "Snapshot",
    "SnapshotStore",
    "SourceEvidence",
    "StoredSnapshot",
    "TaskSpec",
]
