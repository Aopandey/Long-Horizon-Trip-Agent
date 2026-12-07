from __future__ import annotations

import pytest

from trip_agent.agent.llm.scripted import reference_turns
from trip_agent.env.example import example_catalog, example_scenarios


@pytest.fixture
def catalog():
    return example_catalog()


@pytest.fixture
def scenarios():
    return example_scenarios()


@pytest.fixture
def monday(scenarios):
    return scenarios[0]


def reference_script(scenario, check=True):
    """Tool-call turns that rebuild the scenario's reference itinerary, then check and finish."""
    return reference_turns(scenario, check=check)
