"""Pricing must account for cache writes.

On real agent traffic, cache reads and writes were ~97% of all input
tokens, so a cost model that only prices fresh input is not approximating
the answer -- it is answering a different question. These tests pin the
semantics, especially the one that is easy to get backwards: a cache write
costs *more* than fresh input, while a cache read costs much less.
"""

import pytest

from llmcore.model_cards.schema import ContextTier, ModelPricing, TokenPricing


def pricing(**kwargs) -> ModelPricing:
    """Claude Opus 5.5's published rates unless overridden."""
    rates = {"input": 4.0, "output": 20.0, "cached_input": 0.2, "cache_write": 5.0}
    rates.update(kwargs)
    return ModelPricing(per_million_tokens=TokenPricing(**rates))


class TestCacheWriteRate:
    def test_mixed_lifetimes_use_the_full_prompt_to_select_the_tier(self):
        card = pricing(input=2.0, output=10.0, cached_input=0.1, cache_write=2.5, cache_write_12h=5.0)
        card.context_tiers = [
            ContextTier(threshold_tokens=10_000, input_price=2.0, output_price=10.0),
            ContextTier(threshold_tokens=100_000, input_price=4.0, output_price=15.0, cache_write_12h=9.0),
        ]
        assert card.get_cost(5_000, 60, cached_tokens=4_000, cache_write_tokens=7_000,
                             cache_write_12h_tokens=4_000) == pytest.approx(0.0567)
        with pytest.raises(ValueError, match="explicit rate"):
            pricing().get_cost(5_000, 60, cache_write_tokens=7_000, cache_write_12h_tokens=4_000)

    def test_cache_write_is_priced_at_its_own_rate(self):
        # 1M written at $5.00/Mtok, nothing else.
        cost = pricing().get_cost(0, 0, cache_write_tokens=1_000_000)
        assert cost == pytest.approx(5.0)

    def test_cache_write_costs_more_than_fresh_input(self):
        written = pricing().get_cost(0, 0, cache_write_tokens=1_000_000)
        fresh = pricing().get_cost(1_000_000, 0)
        assert written > fresh

    def test_cache_read_costs_far_less_than_fresh_input(self):
        read = pricing().get_cost(1_000_000, 0, cached_tokens=1_000_000)
        fresh = pricing().get_cost(1_000_000, 0)
        assert read == pytest.approx(0.2)
        assert read < fresh / 10

    def test_falls_back_to_input_rate_when_unstated(self):
        # Understates the real premium, but inventing a multiplier would be
        # worse; the fallback is at least a published number.
        cost = pricing(cache_write=None).get_cost(0, 0, cache_write_tokens=1_000_000)
        assert cost == pytest.approx(4.0)

    def test_cache_writes_are_additional_not_a_subset_of_input(self):
        # Providers report cache_creation_input_tokens alongside
        # input_tokens, so the two must add rather than overlap.
        both = pricing().get_cost(1_000_000, 0, cache_write_tokens=1_000_000)
        assert both == pytest.approx(4.0 + 5.0)

    def test_omitting_the_argument_changes_nothing(self):
        # Backward compatibility: every existing caller keeps its answer.
        assert pricing().get_cost(1_000, 500) == pytest.approx(
            pricing().get_cost(1_000, 500, 0, 0)
        )


class TestRealisticAgentTurn:
    """The shape that actually shows up in harness traffic."""

    def test_cache_dominated_turn_is_mostly_not_fresh_input(self):
        # Measured medians for one claude-code turn: a few fresh tokens,
        # ~922k read from cache, ~1k out.
        cost = pricing().get_cost(
            input_tokens=6, output_tokens=962, cached_tokens=0,
            cache_write_tokens=0,
        )
        cached = pricing().get_cost(
            input_tokens=922_403, output_tokens=962, cached_tokens=922_403,
        )
        # Without cache pricing the same turn would be charged at $4/Mtok.
        uncached = pricing().get_cost(input_tokens=922_403, output_tokens=962)
        assert cached < uncached / 10
        assert cost < cached

    def test_ignoring_cache_writes_understates_a_cold_turn(self):
        warm = pricing().get_cost(100_000, 1_000, cached_tokens=100_000)
        cold = pricing().get_cost(
            100_000, 1_000, cached_tokens=100_000, cache_write_tokens=100_000
        )
        assert cold > warm
        assert cold - warm == pytest.approx(0.5)  # 100k at $5/Mtok


class TestReasoningAndBatch:
    """Two fields the cost model declared and read nowhere.

    Flagged by the design-bible reading: `get_cost` declared
    `reasoning_output` and `batch_discount_percent` but consulted neither,
    so a card could state them and a caller be charged the plain rate.
    """

    @staticmethod
    def pricing(**kwargs):
        rates = {"input": 4.0, "output": 20.0, "reasoning_output": 50.0}
        rates.update(kwargs.pop("rates", {}))
        return ModelPricing(per_million_tokens=TokenPricing(**rates), **kwargs)

    def test_reasoning_tokens_use_their_own_rate(self):
        p = self.pricing()
        assert p.get_cost(0, 1_000_000, reasoning_tokens=1_000_000) == pytest.approx(50.0)

    def test_reasoning_is_a_subset_of_output_not_additional(self):
        p = self.pricing()
        # 500k at $50 + 500k at $20, never 1M + 500k.
        assert p.get_cost(0, 1_000_000, reasoning_tokens=500_000) == pytest.approx(35.0)

    def test_reasoning_beyond_output_is_clamped(self):
        p = self.pricing()
        assert p.get_cost(0, 100, reasoning_tokens=10_000) == p.get_cost(
            0, 100, reasoning_tokens=100)

    def test_no_reasoning_rate_falls_back_to_output(self):
        p = self.pricing(rates={"reasoning_output": None})
        assert p.get_cost(0, 1_000_000, reasoning_tokens=1_000_000) == pytest.approx(20.0)

    def test_batch_discount_is_applied(self):
        p = self.pricing(batch_discount_percent=50)
        assert p.get_cost(0, 1_000_000, batch=True) == pytest.approx(10.0)

    def test_batch_discount_covers_the_whole_request(self):
        p = self.pricing(batch_discount_percent=50)
        full = p.get_cost(1_000_000, 1_000_000, cached_tokens=500_000)
        assert p.get_cost(1_000_000, 1_000_000, cached_tokens=500_000,
                          batch=True) == pytest.approx(full / 2)

    def test_no_declared_discount_means_no_discount(self):
        p = self.pricing()
        assert p.get_cost(0, 1_000_000, batch=True) == p.get_cost(0, 1_000_000)

    def test_batch_false_is_the_default(self):
        p = self.pricing(batch_discount_percent=50)
        assert p.get_cost(0, 1_000_000) == pytest.approx(20.0)

    def test_omitting_the_new_arguments_changes_nothing(self):
        p = self.pricing(batch_discount_percent=50)
        assert p.get_cost(1_000, 500) == p.get_cost(1_000, 500, 0, 0, 0, False)
