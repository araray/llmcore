# src/llmcore/model_cards/registry.py
# llmcore/model_cards/registry.py
"""
Model Card Registry - Singleton for managing model metadata.

This module provides the ModelCardRegistry class which:
1. Loads model cards from built-in and user directories
2. Provides lookup by provider/model_id or alias
3. Supports filtering by provider, type, and tags
4. Allows saving user-defined model cards

The registry uses a singleton pattern to ensure consistent state
across the application.

Version: 1.0.0
Phase: Foundation
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock, RLock
from typing import Any

from .schema import (
    ModelCard,
    ModelCardSummary,
    ModelStatus,
    ModelType,
)

logger = logging.getLogger(__name__)
_BUILTIN_PATH = Path(__file__).parent / "default_cards"
_PROVIDER_DIR = re.compile(r"[a-z0-9_-]+")
_METADATA_FILES = frozenset({"index.json", "manifest.json"})


class ModelCardRegistry:
    """
    Singleton registry for model cards.

    Loads cards from:
    1. Built-in defaults (llmcore package's default_cards/)
    2. User overrides (~/.config/llmcore/model_cards/)

    User cards override built-in cards with the same model_id.

    Example:
        >>> registry = ModelCardRegistry.get_instance()
        >>> card = registry.get("openai", "gpt-4o")
        >>> if card:
        ...     print(f"Context: {card.get_context_length()}")
        ...     print(f"Supports vision: {card.capabilities.vision}")
    """

    _instance: ModelCardRegistry | None = None
    _lock: Lock = Lock()

    def __new__(cls) -> ModelCardRegistry:
        """Thread-safe singleton creation."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        """Initialize the registry (only once for singleton)."""
        with self._lock:
            if self._initialized:
                return

            # Provider -> model_id -> ModelCard
            self._cards: dict[str, dict[str, ModelCard]] = {}

            # Alias -> (provider, model_id)
            self._aliases: dict[str, tuple[str, str]] = {}

            # Lowercase model_id -> (provider, original_model_id) for case-insensitive lookup
            self._lowercase_index: dict[str, list[tuple[str, str]]] = {}
            # (provider, model_id) -> the `source` the winning card file
            # declared, used to break same-tier duplicate collisions.
            self._origins: dict[tuple[str, str], str | None] = {}
            #: Same-tier duplicate model_ids seen during the last load.
            self._collisions: list[str] = []

            self._data_lock = RLock()
            self._loaded = False
            self._provider_files: dict[str, tuple[Path, ...]] | None = None
            self._scoped_providers: set[str] = set()
            self._provider_aliases: dict[str, set[str]] = {}
            self._parsed_files: dict[tuple[str, Path], list[tuple[ModelCard, str | None]]] = {}
            self._user_files: tuple[Path, ...] | None = None
            self._bound_user_path: Path | None = None
            self._builtin_path: Path | None = None
            self._user_path: Path | None = None
            self._config: Any = None  # Optional llmcore config object

            self._initialized = True
            logger.debug("ModelCardRegistry instance created")

    @classmethod
    def get_instance(cls) -> ModelCardRegistry:
        """
        Get the singleton instance of ModelCardRegistry.

        Returns:
            The singleton ModelCardRegistry instance.
        """
        return cls()

    @classmethod
    def for_user_path(cls, path: Path) -> ModelCardRegistry:
        """Bind a client-specific card library without scanning built-ins yet."""
        registry = object.__new__(cls)
        registry._initialized = False
        registry.__init__()
        registry._bound_user_path = path
        return registry

    @classmethod
    def reset_instance(cls) -> None:
        """
        Reset the singleton instance (primarily for testing).

        This clears the cached instance, allowing a fresh registry
        to be created on next access.
        """
        with cls._lock:
            instance, cls._instance = cls._instance, None
            if instance is None or not instance._initialized:
                return
        with instance._data_lock:
            instance._clear_indexes()
            instance._discard_scoped_reads()
            instance._builtin_path = instance._user_path = None
            instance._loaded = False

    def configure_from_config(self, config: Any) -> None:
        """
        Configure the registry from an llmcore config object.

        This method should be called by LLMCore during initialization
        to pass the config object to the registry.

        Args:
            config: The confy Config object from LLMCore

        Example:
            >>> # Called internally by LLMCore
            >>> registry = ModelCardRegistry.get_instance()
            >>> registry.configure_from_config(llmcore_instance.config)
        """
        with self._data_lock:
            self._config = config
        logger.debug("ModelCardRegistry configured with llmcore config")

    def _get_configured_user_path(self) -> Path | None:
        """
        Get user_cards_path from stored config.

        Returns:
            Path from config if available and configured, None otherwise.
        """
        if not hasattr(self, "_config") or self._config is None:
            return None

        try:
            # Try config.get() for confy Config
            user_path_str = self._config.get("model_cards.user_cards_path")
            if user_path_str:
                return Path(user_path_str).expanduser()
        except (AttributeError, KeyError, TypeError):
            pass

        try:
            # Try dict-style access
            model_cards_config = self._config.get("model_cards", {})
            if isinstance(model_cards_config, dict):
                user_path_str = model_cards_config.get("user_cards_path")
                if user_path_str:
                    return Path(user_path_str).expanduser()
        except (AttributeError, KeyError, TypeError):
            pass

        return None

    def load(
        self,
        builtin_path: Path | None = None,
        user_path: Path | None = None,
        force_reload: bool = False,
    ) -> None:
        """
        Load model cards from directories.

        Args:
            builtin_path: Path to built-in cards (default: package/default_cards)
            user_path: Path to user cards. Resolution order:
                1. Explicit user_path argument
                2. Config value (model_cards.user_cards_path)
                3. Default: ~/.config/llmcore/model_cards
            force_reload: Reload even if already loaded

        Example:
            >>> registry = ModelCardRegistry.get_instance()
            >>> registry.load()  # Uses defaults or config
            >>> registry.load(force_reload=True)  # Force refresh
            >>> registry.load(user_path=Path("/custom/path"))  # Custom path
        """
        with self._data_lock:
            if self._loaded and not force_reload:
                return
            builtin_path = builtin_path or (None if force_reload else self._builtin_path) or _BUILTIN_PATH
            user_path = user_path or (None if force_reload else self._user_path) or self._default_user_path()
            if force_reload or (builtin_path, user_path) != (self._builtin_path, self._user_path):
                self._discard_scoped_reads()
            self._builtin_path, self._user_path = builtin_path, user_path
            self._clear_indexes()

            # Rebuild global alias precedence in the same sorted order as a fresh full load.
            builtin_count = self._register_files(self._card_paths(builtin_path), "builtin")
            user_count = self._register_files(self._card_paths(user_path), "user")
            self._loaded = True
            self._discard_scoped_reads()
            self._report_collisions()
            logger.info(
                "ModelCardRegistry loaded %d built-in and %d user cards from %s and %s",
                builtin_count, user_count, builtin_path, user_path,
            )

    def _default_user_path(self) -> Path:
        return self._bound_user_path or self._get_configured_user_path() or self.get_default_user_path()

    def _clear_indexes(self) -> None:
        self._cards.clear()
        self._aliases.clear()
        self._lowercase_index.clear()
        self._provider_aliases.clear()
        self._origins.clear()
        self._collisions.clear()

    def _discard_scoped_reads(self) -> None:
        self._provider_files = None
        self._scoped_providers.clear()
        self._parsed_files.clear()
        self._user_files = None

    def _report_collisions(self, start: int = 0) -> None:
        collisions = self._collisions[start:]
        if collisions:
            logger.warning(
                "%d same-tier duplicate model cards resolved by declared origin. First few: %s",
                len(collisions), "; ".join(collisions[:3]),
            )
            for note in collisions:
                logger.debug("Duplicate model card: %s", note)

    @staticmethod
    def _card_paths(root: Path) -> list[Path]:
        # Equal-tier/equal-origin winners depend on sorted paths.
        return sorted(path for path in root.rglob("*.json") if path.name not in _METADATA_FILES)

    def _read_card_file(self, path: Path, source: str) -> list[tuple[ModelCard, str | None]]:
        key = (source, path)
        if key in self._parsed_files:
            return self._parsed_files[key]
        entries = []
        try:
            with open(path, encoding="utf-8") as stream:
                data = json.load(stream)
            for item in data if isinstance(data, list) else [data]:
                if not isinstance(item, dict):
                    logger.warning("Invalid model card record in %s", path)
                    continue
                try:
                    fields = {**item, "source": source}
                    fields.setdefault("last_updated", datetime.now().isoformat())
                    origin = item.get("source")
                    entries.append((ModelCard.model_validate(fields), origin if isinstance(origin, str) else None))
                except Exception as exc:
                    logger.warning("Failed to validate model card in %s: %s", path, exc)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to load model cards in %s: %s", path, exc)
        self._parsed_files[key] = entries
        return entries

    def _register_files(self, paths: Iterable[Path], source: str, provider: str | None = None) -> int:
        count = 0
        for path in paths:
            for card, origin in self._read_card_file(path, source):
                if provider is None or card.provider.lower() == provider:
                    self._register_card(card, declared_origin=origin, path=path)
                    count += 1
        return count

    @staticmethod
    def _read_packaged_layout(root: Path) -> dict[str, tuple[Path, ...]] | None:
        """Read the extra paths for cards stored outside their declared provider."""
        try:
            layout = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if type(layout["layout"]) is not int or layout["layout"] != 1:
                return None
            extras = layout["additional_files"]
            if not isinstance(extras, dict):
                return None
            paths = {}
            for provider, files in extras.items():
                if not _PROVIDER_DIR.fullmatch(provider) or not isinstance(files, list):
                    return None
                relative = tuple(Path(name) for name in files)
                if any(p.is_absolute() or ".." in p.parts or len(p.parts) < 2
                       or p.suffix != ".json" or p.name in _METADATA_FILES for p in relative):
                    return None
                paths[provider] = tuple(root / p for p in relative)
            return paths
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def _ensure_provider(self, provider: str) -> None:
        if self._loaded or provider in self._scoped_providers:
            return
        if self._user_files is None:
            self._builtin_path = self._builtin_path or _BUILTIN_PATH
            self._user_path = self._user_path or self._default_user_path()
            self._provider_files = self._read_packaged_layout(self._builtin_path)
            if self._provider_files is None:
                self.load()
                return
            self._user_files = tuple(self._card_paths(self._user_path))

        paths = self._card_paths(_BUILTIN_PATH / provider) if _PROVIDER_DIR.fullmatch(provider) else []
        extra = self._provider_files.get(provider, ())
        previous_collisions = len(self._collisions)
        self._register_files(sorted(set(paths).union(extra)), "builtin", provider)
        self._register_files(self._user_files, "user", provider)
        self._scoped_providers.add(provider)
        self._report_collisions(previous_collisions)

    #: Hand-curated cards outrank generated ones when two files claim the
    #: same model_id in the same tier. This mirrors cardctl's rule, where
    #: `generate` refuses to touch a builtin card.
    _ORIGIN_PRECEDENCE = {"builtin": 3, "curated": 2, "generated": 1}

    def _register_card(
        self,
        card: ModelCard,
        *,
        declared_origin: str | None = None,
        path: Path | None = None,
    ) -> None:
        """
        Register a card in the registry.

        This updates the main index, aliases, and case-insensitive lookup.

        Args:
            card: ModelCard to register
            declared_origin: The `source` the card file itself declared,
                before the loading tier overwrote it. Used to break ties
                when two files in the same tier claim one model_id.
            path: File the card came from, for the collision warning.
        """
        # Normalize provider to string
        provider = card.provider if isinstance(card.provider, str) else card.provider.value
        provider_lower = provider.lower()

        # Initialize provider dict if needed
        if provider_lower not in self._cards:
            self._cards[provider_lower] = {}

        # A collision *between* tiers is the documented override: user
        # cards replace builtin ones. A collision *within* a tier is a
        # duplicate in the tree, and resolving it by load order means a
        # model's pricing depends on directory iteration. Resolve it by the
        # declared origin instead, and say so.
        existing = self._cards[provider_lower].get(card.model_id)
        if existing is not None and existing.source == card.source:
            previous = self._origins.get((provider_lower, card.model_id))
            incoming_rank = self._ORIGIN_PRECEDENCE.get(declared_origin or "", 0)
            existing_rank = self._ORIGIN_PRECEDENCE.get(previous or "", 0)
            keep_existing = existing_rank >= incoming_rank
            # Recorded rather than warned per card: the packaged tree has 89
            # of these, and 89 warnings on every load would be noise nobody
            # reads. `load()` emits one summary.
            self._collisions.append(
                f"{provider_lower}/{card.model_id} "
                f"(kept '{previous if keep_existing else declared_origin}', "
                f"ignored '{declared_origin if keep_existing else previous}'"
                f"{f' from {path.name}' if path else ''})"
            )
            if keep_existing:
                return

        self._origins[(provider_lower, card.model_id)] = declared_origin
        self._cards[provider_lower][card.model_id] = card

        # Update case-insensitive index
        model_id_lower = card.model_id.lower()
        if model_id_lower not in self._lowercase_index:
            self._lowercase_index[model_id_lower] = []

        # Add to index (avoid duplicates)
        entry = (provider_lower, card.model_id)
        if entry not in self._lowercase_index[model_id_lower]:
            self._lowercase_index[model_id_lower].append(entry)

        # Register aliases
        for alias in card.aliases:
            alias_lower = alias.lower()
            self._aliases[alias_lower] = (provider_lower, card.model_id)
            self._provider_aliases.setdefault(provider_lower, set()).add(alias_lower)

            # Also add alias to case-insensitive index
            if alias_lower not in self._lowercase_index:
                self._lowercase_index[alias_lower] = []
            if entry not in self._lowercase_index[alias_lower]:
                self._lowercase_index[alias_lower].append(entry)

        logger.debug(
            f"Registered model card: {provider_lower}/{card.model_id} "
            f"(source={card.source}, aliases={len(card.aliases)})"
        )

    @staticmethod
    def get_default_user_path() -> Path:
        """
        Get the default user cards path.

        Returns:
            Default path: ~/.config/llmcore/model_cards

        This is the fallback when config is not available or doesn't
        specify a custom path.
        """
        return Path.home() / ".config" / "llmcore" / "model_cards"

    def _ensure_loaded(self) -> None:
        """
        Ensure the full library is available to queries that span providers.

        Uses configured user_cards_path if available, otherwise
        uses the default path (~/.config/llmcore/model_cards).
        """
        if not self._loaded:
            self.load()

    def get(
        self,
        provider: str,
        model_id: str,
        *,
        case_sensitive: bool = False,
    ) -> ModelCard | None:
        """
        Get a model card by provider and model ID.

        Args:
            provider: Provider name (e.g., "openai", "anthropic")
            model_id: Model identifier or alias
            case_sensitive: If True, require exact case match

        Returns:
            ModelCard if found, None otherwise

        Example:
            >>> card = registry.get("openai", "gpt-4o")
            >>> card = registry.get("anthropic", "claude-sonnet-4")  # alias
            >>> card = registry.get("openai", "GPT-4O", case_sensitive=False)
        """
        provider_lower = provider.lower()
        alias_key = model_id.lower()
        with self._data_lock:
            self._ensure_provider(provider_lower)
            if card := self._cards.get(provider_lower, {}).get(model_id):
                return card

            # Alias ownership is global and can change when a different provider has the same alias.
            if alias_key in self._provider_aliases.get(provider_lower, ()):
                self._ensure_loaded()
                pair = self._aliases.get(alias_key)
                if pair is not None and pair[0] == provider_lower:
                    return self._cards[provider_lower].get(pair[1])

            if not case_sensitive:
                for idx_provider, idx_model in self._lowercase_index.get(alias_key, ()):
                    if idx_provider == provider_lower:
                        return self._cards[provider_lower][idx_model]
            return None

    def get_by_alias(self, alias: str) -> ModelCard | None:
        """
        Get a model card by alias (any provider).

        Args:
            alias: Model alias to look up

        Returns:
            ModelCard if found, None otherwise
        """
        with self._data_lock:
            self._ensure_loaded()
            if pair := self._aliases.get(alias.lower()):
                provider, model_id = pair
                return self._cards[provider].get(model_id)
            return None

    def list_cards(
        self,
        provider: str | None = None,
        model_type: ModelType | str | None = None,
        tags: list[str] | None = None,
        status: ModelStatus | str | None = None,
        include_deprecated: bool = True,
    ) -> list[ModelCardSummary]:
        """
        List model cards with optional filtering.

        Args:
            provider: Filter by provider name
            model_type: Filter by model type (chat, embedding, etc.)
            tags: Filter by tags (any match)
            status: Filter by lifecycle status
            include_deprecated: Include deprecated/legacy models

        Returns:
            List of ModelCardSummary objects

        Example:
            >>> # List all chat models
            >>> cards = registry.list_cards(model_type="chat")
            >>>
            >>> # List OpenAI models with vision
            >>> cards = registry.list_cards(provider="openai", tags=["vision"])
        """
        with self._data_lock:
            if provider:
                provider = provider.lower()
                self._ensure_provider(provider)
                cards = tuple(self._cards.get(provider, {}).values())
            else:
                self._ensure_loaded()
                cards = tuple(card for group in self._cards.values() for card in group.values())
        summaries: list[ModelCardSummary] = []

        target_type: str | None = None
        if model_type:
            target_type = model_type if isinstance(model_type, str) else model_type.value

        target_status: str | None = None
        if status:
            target_status = status if isinstance(status, str) else status.value

        for card in cards:
            # Apply type filter
            card_type = (
                card.model_type if isinstance(card.model_type, str) else card.model_type.value
            )
            if target_type and card_type != target_type:
                continue

            # Apply status filter
            card_status = card.lifecycle.status
            if isinstance(card_status, ModelStatus):
                card_status = card_status.value

            if target_status and card_status != target_status:
                continue

            # Apply deprecated filter
            if not include_deprecated and card_status in ("deprecated", "legacy", "retired"):
                continue

            # Apply tags filter (any match)
            if tags and not any(t in card.tags for t in tags):
                continue

            summaries.append(ModelCardSummary.from_card(card))

        return summaries

    def get_context_length(
        self,
        provider: str,
        model_id: str,
        default: int = 4096,
    ) -> int:
        """
        Get context length for a model.

        Args:
            provider: Provider name
            model_id: Model identifier
            default: Default value if model not found

        Returns:
            Context length in tokens
        """
        card = self.get(provider, model_id)
        if card:
            return card.get_context_length()
        return default

    def get_pricing(
        self,
        provider: str,
        model_id: str,
    ) -> dict[str, Any] | None:
        """
        Get pricing information for a model.

        Args:
            provider: Provider name
            model_id: Model identifier

        Returns:
            Dict with pricing info or None if not available
        """
        card = self.get(provider, model_id)
        if not card or not card.pricing:
            return None

        info: dict[str, Any] = {
            "currency": card.pricing.currency,
            "batch_discount_percent": card.pricing.batch_discount_percent,
        }
        # A model billed per image or per second has no token rates, so
        # these keys are absent rather than zero -- reading a missing rate
        # as free is the mistake this whole area keeps making.
        tokens = card.pricing.per_million_tokens
        if tokens is not None:
            info.update({
                "input": tokens.input,
                "output": tokens.output,
                "cached_input": tokens.cached_input,
                "reasoning_output": tokens.reasoning_output,
            })
        if card.pricing.per_unit is not None:
            info["per_unit"] = {
                field: value
                for field in card.pricing.per_unit.UNITS
                if (value := getattr(card.pricing.per_unit, field)) is not None
            }
        return info

    def get_providers(self) -> list[str]:
        """
        Get list of providers that have cards registered.

        Returns:
            List of provider names
        """
        with self._data_lock:
            self._ensure_loaded()
            return list(self._cards)

    def get_models_for_provider(self, provider: str) -> list[str]:
        """
        Get list of model IDs for a provider.

        Args:
            provider: Provider name

        Returns:
            List of model IDs
        """
        provider_lower = provider.lower()
        with self._data_lock:
            self._ensure_provider(provider_lower)
            return list(self._cards.get(provider_lower, {}))

    def save_card(
        self,
        card: ModelCard,
        *,
        user_override: bool = True,
    ) -> Path:
        """
        Save a model card to disk.

        Args:
            card: ModelCard to save
            user_override: If True, save to user directory; else to package

        Returns:
            Path where the card was saved

        Example:
            >>> card = ModelCard(
            ...     model_id="my-custom-model",
            ...     provider="ollama",
            ...     model_type="chat",
            ...     context=ModelContext(max_input_tokens=8192),
            ... )
            >>> path = registry.save_card(card)
        """
        with self._data_lock:
            # Determine base path
            if user_override:
                base_path = self._user_path or self._default_user_path()
            else:
                base_path = self._builtin_path or _BUILTIN_PATH

            # Get provider string
            provider = card.provider if isinstance(card.provider, str) else card.provider.value
            provider_lower = provider.lower()

            # Create provider directory
            provider_dir = base_path / provider_lower
            provider_dir.mkdir(parents=True, exist_ok=True)

            # Create safe filename from model_id
            safe_id = card.model_id.replace("/", "_").replace(":", "_").replace("\\", "_")
            file_path = provider_dir / f"{safe_id}.json"

            # Update source and timestamp
            card_data = card.model_dump(exclude_none=True, mode="json")
            card_data["source"] = "user" if user_override else "builtin"
            card_data["last_updated"] = datetime.now().isoformat()

            # Write to file
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(card_data, f, indent=2, default=str)

            card.source = card_data["source"]
            if self._loaded:
                self._register_card(card)
            else:
                # New or edited files must participate in the next ordered provider load.
                self._clear_indexes()
                self._discard_scoped_reads()

            logger.info(f"Saved model card to {file_path}")
            return file_path

    def remove_card(
        self,
        provider: str,
        model_id: str,
        *,
        delete_file: bool = False,
    ) -> bool:
        """
        Remove a model card from the registry.

        Args:
            provider: Provider name
            model_id: Model identifier
            delete_file: If True, also delete the source file

        Returns:
            True if card was removed
        """
        with self._data_lock:
            self._ensure_loaded()

            provider_lower = provider.lower()
            if provider_lower not in self._cards:
                return False

            if model_id not in self._cards[provider_lower]:
                return False

            card = self._cards[provider_lower][model_id]

            # Remove aliases
            for alias in card.aliases:
                alias_lower = alias.lower()
                if alias_lower in self._aliases:
                    del self._aliases[alias_lower]

            # Remove from main index
            del self._cards[provider_lower][model_id]

            # Remove from case-insensitive index
            model_id_lower = model_id.lower()
            if model_id_lower in self._lowercase_index:
                self._lowercase_index[model_id_lower] = [
                    entry
                    for entry in self._lowercase_index[model_id_lower]
                    if entry != (provider_lower, model_id)
                ]
                if not self._lowercase_index[model_id_lower]:
                    del self._lowercase_index[model_id_lower]

            logger.info(f"Removed model card: {provider_lower}/{model_id}")
            return True

    def stats(self) -> dict[str, Any]:
        """
        Get registry statistics.

        Returns:
            Dict with statistics about the registry
        """
        with self._data_lock:
            self._ensure_loaded()

            total_cards = sum(len(cards) for cards in self._cards.values())
            cards_by_provider = {provider: len(cards) for provider, cards in self._cards.items()}

            return {
                "total_cards": total_cards,
                "providers": len(self._cards),
                "aliases": len(self._aliases),
                "cards_by_provider": cards_by_provider,
                "loaded": self._loaded,
                "builtin_path": str(self._builtin_path) if self._builtin_path else None,
                "user_path": str(self._user_path) if self._user_path else None,
            }


# =============================================================================
# Module-Level Convenience Functions
# =============================================================================


def get_model_card_registry() -> ModelCardRegistry:
    """
    Get the model card registry singleton.

    This is the recommended way to access the registry.

    Returns:
        The singleton ModelCardRegistry instance

    Example:
        >>> from llmcore.model_cards import get_model_card_registry
        >>> registry = get_model_card_registry()
        >>> card = registry.get("openai", "gpt-4o")
    """
    return ModelCardRegistry.get_instance()


@lru_cache(maxsize=128)
def get_model_card(provider: str, model_id: str) -> ModelCard | None:
    """
    Cached lookup for a model card.

    This function caches results for performance in hot paths.
    Use registry.get() directly if you need fresh data.

    Args:
        provider: Provider name
        model_id: Model identifier

    Returns:
        ModelCard if found, None otherwise
    """
    registry = get_model_card_registry()
    return registry.get(provider, model_id)


def clear_model_card_cache() -> None:
    """
    Clear the model card lookup cache.

    Call this after modifying cards to ensure fresh data.
    """
    get_model_card.cache_clear()
