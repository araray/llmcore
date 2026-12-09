"""A pool member that cannot be built is skipped, not fatal.

A member whose provider has no key raised ``ConfigError`` out of the whole
call, although a peer that could answer was next in the pool. A member whose
key the vendor rejected already failed over; one with no key at all did not.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from llmcore.exceptions import ConfigError, NoTargetAvailableError
from llmcore.routing.manager import RoutingManager
from llmcore.routing.models import RoutingRequest, Target

from .conftest import FakeProvider, FakeProviderManager

POOLS = """
[routing]
default_pool = "main"
max_attempts = 2
[routing.pools.main]
targets = ["alpha:big", "beta:mid", "gamma:small"]
strategy = "priority"
[routing.pools.wide]
targets = ["alpha:big", "beta:mid", "gamma:small", "ollama:local"]
strategy = "priority"
[routing.lanes.deep]
target = "alpha:big"
"""


class KeylessProviderManager(FakeProviderManager):
    """Some providers have no key: asking about them says so, resolving them raises."""

    def __init__(self, providers: dict[str, FakeProvider], keyless: set[str]) -> None:
        super().__init__(providers)
        self.keyless = keyless
        self.asked: list[str] = []

    def resolution_problem(self, target: Any, *, autoprovision: bool = True) -> str | None:
        parsed = target if isinstance(target, Target) else Target.parse(target)
        self.asked.append(parsed.key)
        if parsed.provider in self.keyless:
            return (
                f"provider '{parsed.provider}' is not configured and no credential was found; "
                f"set one of: {parsed.provider.upper()}_API_KEY"
            )
        return None

    def resolve_target(self, target: Any, *, autoprovision: bool = True, cache: bool = True):
        parsed = target if isinstance(target, Target) else Target.parse(target)
        if parsed.provider in self.keyless:
            raise ConfigError(f"Provider '{parsed.provider}' is not configured.")
        return super().resolve_target(target, autoprovision=autoprovision, cache=cache)


def _request() -> RoutingRequest:
    return RoutingRequest(prompt="hello")


class TestPlanning:
    @pytest.mark.asyncio
    async def test_the_next_member_is_chosen(self, providers, make_config, runner):
        keyless = KeylessProviderManager(providers, {"alpha"})
        mgr = RoutingManager(keyless, config=make_config(POOLS))

        result = await mgr.execute(_request(), runner)

        assert result.target.key == "beta:mid"
        assert providers["alpha"].calls == 0
        assert providers["beta"].calls == 1
        assert "alpha:big" not in keyless.resolutions

    @pytest.mark.asyncio
    async def test_the_plan_says_what_to_set(self, providers, make_config):
        mgr = RoutingManager(
            KeylessProviderManager(providers, {"alpha"}), config=make_config(POOLS)
        )
        plan = await mgr.plan(_request())
        by_key = {candidate.target.key: candidate for candidate in plan.candidates}

        assert plan.chosen.key == "beta:mid"
        assert by_key["alpha:big"].eligible is False
        assert by_key["alpha:big"].reason.startswith("not_configured:")
        assert "ALPHA_API_KEY" in by_key["alpha:big"].reason
        assert by_key["beta:mid"].eligible is True

    @pytest.mark.asyncio
    async def test_a_skipped_member_does_not_use_up_an_attempt(
        self, providers, make_config, runner
    ):
        """``max_attempts`` caps paid attempts. Nothing was sent to a keyless member."""
        keyless = KeylessProviderManager(providers, {"alpha", "beta", "gamma"})
        mgr = RoutingManager(keyless, config=make_config(POOLS))

        result = await mgr.execute(_request(), runner, pool="wide")

        assert result.target.key == "ollama:local"
        assert len(result.attempts) == 1

    @pytest.mark.asyncio
    async def test_no_usable_member_names_every_reason(self, providers, make_config, runner):
        keyless = KeylessProviderManager(providers, {"alpha", "beta", "gamma"})
        mgr = RoutingManager(keyless, config=make_config(POOLS))

        with pytest.raises(NoTargetAvailableError) as caught:
            await mgr.execute(_request(), runner)

        message = str(caught.value)
        for variable in ("ALPHA_API_KEY", "BETA_API_KEY", "GAMMA_API_KEY"):
            assert variable in message
        assert all(provider.calls == 0 for provider in providers.values())

    @pytest.mark.asyncio
    async def test_the_warning_is_logged_once(self, providers, make_config, runner, caplog):
        mgr = RoutingManager(
            KeylessProviderManager(providers, {"alpha"}), config=make_config(POOLS)
        )
        with caplog.at_level(logging.WARNING, logger="llmcore.routing.manager"):
            for _ in range(3):
                await mgr.execute(_request(), runner)
        warnings = [r for r in caplog.records if "alpha:big cannot be used" in r.getMessage()]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_a_provider_manager_that_cannot_say_changes_nothing(
        self, provider_manager, providers, make_config, runner
    ):
        result = await RoutingManager(provider_manager, config=make_config(POOLS)).execute(
            _request(), runner
        )
        assert result.target.key == "alpha:big"


class TestExecution:
    @pytest.mark.asyncio
    async def test_a_named_target_still_raises_the_configuration_error(
        self, providers, make_config, runner
    ):
        """The caller asked for it by name; there is nothing to move on to."""
        mgr = RoutingManager(
            KeylessProviderManager(providers, {"alpha"}), config=make_config(POOLS)
        )
        with pytest.raises(ConfigError, match="alpha"):
            await mgr.execute(_request(), runner, target="alpha:big")

    @pytest.mark.asyncio
    async def test_a_member_that_fails_to_build_during_the_call_is_skipped(
        self, providers, make_config, runner
    ):
        """Planning thought it usable; building it failed. Same outcome: move on."""

        class BuildsBadly(FakeProviderManager):
            def resolve_target(self, target, *, autoprovision=True, cache=True):
                parsed = target if isinstance(target, Target) else Target.parse(target)
                if parsed.provider == "alpha":
                    raise ConfigError("Could not autoprovision provider 'alpha': boom")
                return super().resolve_target(target, autoprovision=autoprovision, cache=cache)

        mgr = RoutingManager(BuildsBadly(providers), config=make_config(POOLS))
        result = await mgr.execute(_request(), runner)

        assert result.target.key == "beta:mid"
        assert len(result.attempts) == 1

    @pytest.mark.asyncio
    async def test_nothing_buildable_reports_the_build_errors(self, providers, make_config, runner):
        class BuildsNothing(FakeProviderManager):
            def resolve_target(self, target, *, autoprovision=True, cache=True):
                raise ConfigError("Could not autoprovision: boom")

        mgr = RoutingManager(BuildsNothing(providers), config=make_config(POOLS))
        with pytest.raises(NoTargetAvailableError) as caught:
            await mgr.execute(_request(), runner)
        assert "not_configured" in str(caught.value)
        assert all(provider.calls == 0 for provider in providers.values())
