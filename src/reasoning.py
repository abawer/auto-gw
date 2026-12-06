REASONING_EFFORT_RANKS = {
    "none": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 5,
    "max": 6,
}
DEFAULT_MINIMUM_REASONING_EFFORT = "medium"


def ensure_minimum_reasoning_effort(payload, minimum=DEFAULT_MINIMUM_REASONING_EFFORT):
    """Ensure reasoning_effort is present and at least the configured minimum."""
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str):
        payload["reasoning_effort"] = minimum
        return
    rank = REASONING_EFFORT_RANKS.get(effort.strip().lower())
    if rank is None or rank < REASONING_EFFORT_RANKS[minimum]:
        payload["reasoning_effort"] = minimum
