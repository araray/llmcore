# tests/bridge/test_proxy_startup_log.py
"""``llmcore-bridge proxy`` does not write its token to the log.

At startup the command prints the three variables a harness needs. They used
to include the proxy's token in clear text, and a log is copied to files and
collectors the token should not reach. This runs the command's own startup
code with the web server replaced, and reads what it logged.
"""

from __future__ import annotations

import argparse
import logging

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("starlette")

from llmcore.bridge import cli

TOKEN = "proxy-token-that-must-not-be-logged"


class _Config:
    def __init__(self, values: dict) -> None:
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _Core:
    def __init__(self, values: dict) -> None:
        self.config = _Config(values)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _Server:
    """Stands in for ``uvicorn.Server``: starting it returns at once."""

    def __init__(self, config) -> None:
        self.config = config

    async def serve(self) -> None:
        return None


async def _startup_log(monkeypatch, caplog, *, config_values: dict, **cli_args) -> str:
    import uvicorn

    import llmcore

    core = _Core(config_values)

    async def create(**_kwargs):
        return core

    monkeypatch.setattr(llmcore.LLMCore, "create", create)
    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda app, **kwargs: (app, kwargs))
    monkeypatch.setattr(cli, "_set_parent_death_signal", lambda: None)
    args = argparse.Namespace(
        config=None,
        env_prefix="LLMCORE",
        host=None,
        port=None,
        api_key=None,
        default_model=None,
        log_level="INFO",
    )
    for name, value in cli_args.items():
        setattr(args, name, value)

    with caplog.at_level(logging.INFO, logger=cli.logger.name):
        assert await cli._proxy_async(args) == 0

    assert core.closed
    return caplog.text


@pytest.mark.asyncio
async def test_a_token_from_the_configuration_is_not_logged(monkeypatch, caplog):
    log = await _startup_log(monkeypatch, caplog, config_values={"routing.proxy.api_key": TOKEN})

    assert TOKEN not in log
    assert "OPENAI_API_KEY=<the token set as routing.proxy.api_key or --api-key>" in log
    assert "auth=bearer token" in log
    # The rest of what a harness needs is still printed.
    assert "OPENAI_BASE_URL=http://127.0.0.1:8900/v1" in log
    assert "OPENAI_MODEL=auto" in log


@pytest.mark.asyncio
async def test_a_token_from_the_command_line_is_not_logged(monkeypatch, caplog):
    log = await _startup_log(monkeypatch, caplog, config_values={}, api_key=TOKEN, port=9123)

    assert TOKEN not in log
    assert "OPENAI_BASE_URL=http://127.0.0.1:9123/v1" in log


@pytest.mark.asyncio
async def test_without_a_token_the_placeholder_is_printed_ready_to_paste(monkeypatch, caplog):
    log = await _startup_log(monkeypatch, caplog, config_values={})

    assert "OPENAI_API_KEY=llmcore-local" in log
    assert "auth=none, loopback only" in log
