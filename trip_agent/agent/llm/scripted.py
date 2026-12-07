"""Deterministic stand-in for an LLM, for tests and dry runs of the pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from trip_agent.agent.llm.base import LLMResponse, ToolCall
from trip_agent.env.models import Scenario, format_clock


def call(name: str, **arguments) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


class ScriptedClient:
    """Replays a fixed list of turns, or asks a policy function for the next turn.

    Each turn is a list of ToolCall (or a plain string for a text-only reply). After the script
    runs out it replies with a finish call so an episode always ends.
    """

    model = "scripted"

    def __init__(self, turns: Iterable[list[ToolCall] | str] | None = None, policy: Callable | None = None):
        self._turns = list(turns or [])
        self._policy = policy
        self.requests: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict], *, seed: int | None = None) -> LLMResponse:
        self.requests.append(list(messages))
        if self._policy is not None:
            turn = self._policy(messages)
        elif self._turns:
            turn = self._turns.pop(0)
        else:
            turn = [call("finish", notes="script finished")]
        if isinstance(turn, str):
            return LLMResponse(content=turn, prompt_tokens=10, completion_tokens=5)
        return LLMResponse(content="", tool_calls=list(turn), prompt_tokens=10, completion_tokens=5)


def reference_turns(scenario: Scenario, check: bool = True) -> list[list[ToolCall]]:
    """Tool-call turns that rebuild the scenario's reference itinerary, then check and finish."""
    reference = scenario.reference_itinerary
    turns = [[call("set_hotel", hotel_id=reference.hotel_id)]]
    for item in reference.items:
        args = {"day": item.day, "place_id": item.place_id, "start": format_clock(item.start)}
        if item.meal_type:
            args["meal_type"] = item.meal_type.value
        turns.append([call("search_places", place_ids=[item.place_id]), call("add_item", **args)])
    if check:
        turns.append([call("check_itinerary")])
    turns.append([call("finish", notes="reference plan replayed")])
    return turns


class ReferenceClient:
    """Offline stand-in for the model: each run replays its scenario's hidden reference plan.

    It reads the answer, so its scores are not results. It exists to run the whole pipeline (data,
    corruption, tools, policies, storage, scoring and reports) end to end with no model server or
    GPU, for example in CI. Select it with `llm: {provider: reference}`.
    """

    model = "reference-replay"

    def for_scenario(self, scenario: Scenario) -> ScriptedClient:
        return ScriptedClient(reference_turns(scenario))

    def chat(self, messages: list[dict], tools: list[dict], *, seed: int | None = None) -> LLMResponse:
        raise RuntimeError("ReferenceClient needs a scenario: call for_scenario() first")
