"""Every forecasting debate workflow uses Tavily and prediction markets; AskNews is off."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def _run_bot_environment(workflow_name: str) -> dict[str, Any]:
    workflow = yaml.safe_load((_WORKFLOWS_DIR / workflow_name).read_text())
    run_bot_steps = [step for job in workflow["jobs"].values() for step in job["steps"] if step.get("id") == "run_bot"]
    assert len(run_bot_steps) == 1
    return run_bot_steps[0]["env"]


@pytest.mark.parametrize(
    "workflow_name",
    [
        "run_bot_on_mantic.yaml",
        "run_bot_on_metaculus_cup.yaml",
        "run_bot_on_tournament.yaml",
        "run_bot_on_minibench.yaml",
    ],
)
def test_asknews_is_off_for_every_debate_workflow(workflow_name: str) -> None:
    environment = _run_bot_environment(workflow_name)

    assert environment["ASKNEWS_ENABLED"] == "false"
    assert not [name for name in environment if name.startswith("ASKNEWS_") and name != "ASKNEWS_ENABLED"]
    assert environment["DEBATE_TAVILY_ENABLED"] == "true"
