"""Read llmcore's effective configuration independently of its runtime facade."""

from __future__ import annotations

import logging
import tomllib
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from confy.loader import Config

logger = logging.getLogger(__name__)


def _load_package_defaults() -> dict[str, Any]:
    try:
        config_path = files("llmcore.config").joinpath("default_config.toml")
        with config_path.open("rb") as stream:
            return tomllib.load(stream)
    except Exception as exc:
        logger.warning("Could not load default config from package: %s. Using minimal defaults.", exc)
        return {"llmcore": {"default_provider": "ollama"}}


def _config_sources(
    config_file_path: str | None,
    *,
    defaults: dict[str, Any],
    probe_vector_backend: bool = True,
) -> dict[str, Any]:
    from confy.loader import Config

    vector = defaults.get("storage", {}).get("vector", {})
    if probe_vector_backend and vector.get("type") == "chromadb":
        from ..storage.chromadb_vector import chromadb_available

        # Apply the fallback to packaged defaults before loading explicit layers.
        if not chromadb_available:
            vector["type"] = ""

    user_config = Path("~/.config/llmcore/config.toml").expanduser()
    file_paths = [str(user_config)] if user_config.exists() else []
    if config_file_path:
        file_paths.append(config_file_path)

    app_defaults: dict[str, dict[str, Any]] = {"wairu": {}}
    app_prefixes: dict[str, str] = {}
    try:
        from semantiscan.config.loader import DEFAULT_CONFIG as semantiscan_defaults

        app_defaults["semantiscan"] = semantiscan_defaults
        app_prefixes["semantiscan"] = "SEMANTISCAN"
    except ImportError:
        pass

    return {
        "defaults": defaults,
        "file_paths": file_paths or None,
        **({"required_file_paths": (config_file_path,)} if config_file_path
           and getattr(Config, "supports_required_file_paths", False) is True else {}),
        "app_defaults": app_defaults,
        "app_prefixes": app_prefixes or None,
    }


def _load_config(
    sources: dict[str, Any],
    *,
    config_overrides: dict[str, Any] | None,
    env_prefix: str | None,
    load_dotenv_file: bool,
) -> Config:
    from confy.loader import Config

    return Config(
        **sources,
        prefix=env_prefix,
        overrides_dict=config_overrides,
        load_dotenv_file=load_dotenv_file,
    )


def load_config(
    config_file_path: str | None = None,
    *,
    config_overrides: dict[str, Any] | None = None,
    env_prefix: str | None = "LLMCORE",
    load_dotenv_file: bool = True,
    probe_vector_backend: bool = True,
) -> Config:
    """Read configuration before creating an llmcore client.

    Set `load_dotenv_file=False` to use the inherited environment. Set
    `probe_vector_backend=False` when only settings such as provider
    routes or the session store are needed. In that case the packaged
    vector default remains as declared, without checking Chroma support.
    """
    sources = _config_sources(
        config_file_path,
        defaults=_load_package_defaults(),
        probe_vector_backend=probe_vector_backend,
    )
    return _load_config(
        sources,
        config_overrides=config_overrides,
        env_prefix=env_prefix,
        load_dotenv_file=load_dotenv_file,
    )
