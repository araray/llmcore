"""Shape the model's retry history while keeping native call identities."""

_OMITTED = "\n[... omitted ...]\n"


def clip_retry_history(rows: list[dict], max_chars: int, *, keep_tail: bool = False) -> bool:
    """Clip rendered history rows in place and report whether any text changed.

    Only observations, expected outcomes and tool result text are clipped.
    Use a disposable projection of the history. Native call identifiers,
    arguments, positions and statuses remain available in the projection.
    """
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("Retry history excerpt size must be a positive character count")

    def clip(record, field, marker, limit):
        if not isinstance(record, dict) or not isinstance(value := record.get(field), str) or len(value) <= limit:
            return False
        retained = limit - len(_OMITTED)
        if keep_tail and retained >= 2:
            tail = retained // 2
            record[field] = value[:retained - tail] + _OMITTED + value[-tail:]
        else:
            record[field] = value[:limit]
        record[marker] = True
        return True

    changed = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        observation, result = row.get("observation"), row.get("tool_result")
        changed |= clip(observation, "content", "truncated", max_chars)
        changed |= clip(observation, "expected_outcome", "expected_outcome_truncated", max_chars)
        changed |= clip(result, "content", "truncated", max_chars)
        if isinstance(result, dict) and isinstance(calls := result.get("calls"), list) and calls:
            limit = max_chars // len(calls)
            if not keep_tail:
                # Hosted replay keeps its original prefix projection.
                limit = max(1, limit)
            for call in calls:
                changed |= clip(call, "content", "truncated", limit)
    return changed
