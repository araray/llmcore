"""Every key shipped in ``[moderation]`` reaches the gateway or the policy.

llmcore's own call paths do not read the table: a host builds the gateway and
the policy from it. That makes the table easy to mistake for dead
configuration, and easy to let rot. Each packaged key is changed here in turn,
and the change must show in what the builders return.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("openai")

from llmcore import LLMCore
from llmcore.moderation import (
    ModerationAction,
    NoopGateway,
    OpenAIModerationGateway,
    build_moderation_gateway,
    build_moderation_policy,
)


@pytest.fixture
def table(monkeypatch) -> dict[str, Any]:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    packaged = dict(LLMCore._load_package_defaults()["moderation"])
    return {**packaged, "enabled": True, "api_key": "sk-test"}


def _built(section: dict[str, Any]) -> dict[str, Any]:
    """What a host gets from the table, reduced to comparable values."""
    gateway = build_moderation_gateway({"moderation": section})
    policy = build_moderation_policy({"moderation": section})
    return {
        "gateway": type(gateway).__name__,
        "model": getattr(gateway, "model", None),
        "timeout": getattr(gateway, "timeout", None),
        "max_retries": getattr(gateway, "max_retries", None),
        "fail_safe": policy.fail_safe,
        "default_action": policy.default_action,
    }


#: key -> a value different from the packaged one
CHANGED = {
    "enabled": False,
    "provider": "noop",
    "model": "another-moderation-model",
    "fail_safe": False,
    "default_action": "warn",
    "timeout": 5.0,
    "max_retries": 0,
}


def test_the_packaged_table_is_covered_key_by_key():
    """A key added to the table needs a row in ``CHANGED``."""
    packaged = LLMCore._load_package_defaults()["moderation"]
    assert set(packaged) == set(CHANGED)


@pytest.mark.parametrize("key", sorted(CHANGED))
def test_changing_a_key_changes_what_is_built(table, key):
    assert table[key] != CHANGED[key], "the packaged value moved; pick another one"

    before = _built(table)
    after = _built({**table, key: CHANGED[key]})

    assert before != after, f"[moderation] {key} is not read by the builders"


def test_the_packaged_values_as_built(table):
    built = _built(table)

    assert built["gateway"] == OpenAIModerationGateway.__name__
    assert built["model"] == "omni-moderation-latest"
    assert (built["timeout"], built["max_retries"]) == (30.0, 2)
    assert (built["fail_safe"], built["default_action"]) == (True, ModerationAction.BLOCK)


def test_the_packaged_table_ships_disabled():
    packaged = LLMCore._load_package_defaults()["moderation"]
    assert build_moderation_gateway({"moderation": packaged}) is None
    assert isinstance(
        build_moderation_gateway({"moderation": {**packaged, "enabled": True, "provider": "noop"}}),
        NoopGateway,
    )
