"""A shorter prompt keeps the evidence endpoints and every call position."""

import pytest

from llmcore.agents.cognitive.history_projection import clip_retry_history


@pytest.mark.parametrize("budget", [128, 1], ids=["head-and-tail", "smaller-than-batch"])
def test_history_retry_clips_text_and_preserves_native_outcomes(budget):
    output = "START " + "α" * 250 + " FAILED"
    call = {"provider_call_id": "native-1", "effect_id": "effect-1", "name": "verify",
            "status": "failed", "arguments": {"target": "suite"}}
    idle = {"provider_call_id": "native-2", "effect_id": "effect-2", "name": "read_file_lines",
            "status": "not_dispatched", "arguments": {"path": "result.txt"}, "content": ""}
    row = {
        "iteration_number": 1, "required_evidence": {"receipt": 17, "text": "Complete verified citation"},
        "observation": {"content": output, "expected_outcome": "Expected success"},
        "tool_result": {"content": output, "calls": [{**call, "content": output}, idle.copy()]},
    }

    assert clip_retry_history([row], budget, keep_tail=True)
    result = row["tool_result"]
    failure, skipped = result["calls"]
    assert {key: failure[key] for key in call} == call
    assert skipped == idle
    assert row["required_evidence"] == {"receipt": 17, "text": "Complete verified citation"}
    assert row["observation"]["truncated"] and result["truncated"] and failure["truncated"]
    assert len(result["content"]) == budget
    assert len(failure["content"]) == budget // 2
    if budget > 1:
        assert failure["content"].startswith("START ")
        assert failure["content"].endswith(" FAILED")
        assert "[... omitted ...]" in failure["content"]
    assert not clip_retry_history([row], budget, keep_tail=True)
