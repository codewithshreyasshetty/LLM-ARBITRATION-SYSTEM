"""LangGraph orchestration: input parsing -> parallel critic dispatch ->
collection -> disagreement detection -> adjudication -> verdict synthesis.

Includes graceful degradation (a failed critic doesn't kill the run) and a
short-circuit path when every critic gives the output a clean bill of health.
"""
from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.adjudicator import Adjudicator
from app.critics import Critic, build_critics
from app.disagreement import all_clean, detect_disagreements
from app.models import CritiqueReport, Dimension, Disagreement, Verdict


class ArbitrationState(TypedDict, total=False):
    output_text: str
    original_prompt: Optional[str]
    reports: Annotated[list[CritiqueReport], operator.add]
    disagreements: list[Disagreement]
    degraded: list[Dimension]
    verdict: Verdict


def _parse_input(state: ArbitrationState) -> ArbitrationState:
    text = state["output_text"].strip()
    if not text:
        raise ValueError("output_text must not be empty")
    return {"output_text": text, "original_prompt": state.get("original_prompt")}


def _make_critic_node(critic: Critic):
    def node(state: ArbitrationState) -> ArbitrationState:
        report = critic.run(state["output_text"], state.get("original_prompt"))
        return {"reports": [report]}

    return node


def _collect(state: ArbitrationState) -> ArbitrationState:
    degraded = [r.dimension for r in state["reports"] if r.error]
    return {"degraded": degraded}


def _detect_disagreement(state: ArbitrationState) -> ArbitrationState:
    return {"disagreements": detect_disagreements(state["reports"])}


def _route_after_disagreement(state: ArbitrationState) -> str:
    if all_clean(state["reports"]) and not state["disagreements"]:
        return "short_circuit"
    return "adjudicate"


def _short_circuit_pass(state: ArbitrationState) -> ArbitrationState:
    from app.models import Verdict

    verdict = Verdict(
        overall_score=9.5,
        confidence=0.95,
        summary="All critics independently agreed the response is clean; no disagreements detected.",
        critic_reports=state["reports"],
        disagreements=[],
        degraded_dimensions=state["degraded"],
    )
    return {"verdict": verdict}


def _adjudicate(state: ArbitrationState) -> ArbitrationState:
    adjudicator = Adjudicator()
    verdict = adjudicator.adjudicate(
        output_text=state["output_text"],
        original_prompt=state.get("original_prompt"),
        reports=state["reports"],
        disagreements=state["disagreements"],
        degraded=state["degraded"],
    )
    return {"verdict": verdict}


def build_graph():
    graph = StateGraph(ArbitrationState)
    critics = build_critics()

    graph.add_node("parse_input", _parse_input)
    for critic in critics:
        graph.add_node(f"critic_{critic.dimension.value}", _make_critic_node(critic))
    graph.add_node("collect", _collect)
    graph.add_node("detect_disagreement", _detect_disagreement)
    graph.add_node("short_circuit", _short_circuit_pass)
    graph.add_node("adjudicate", _adjudicate)

    graph.set_entry_point("parse_input")
    # fan-out: all three critics run in parallel off of parse_input
    for critic in critics:
        graph.add_edge("parse_input", f"critic_{critic.dimension.value}")
    # fan-in: collect waits for all critic branches
    for critic in critics:
        graph.add_edge(f"critic_{critic.dimension.value}", "collect")

    graph.add_edge("collect", "detect_disagreement")
    graph.add_conditional_edges(
        "detect_disagreement",
        _route_after_disagreement,
        {"short_circuit": "short_circuit", "adjudicate": "adjudicate"},
    )
    graph.add_edge("short_circuit", END)
    graph.add_edge("adjudicate", END)

    return graph.compile()


_compiled_graph = None


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_arbitration(output_text: str, original_prompt: str | None = None) -> Verdict:
    graph = get_compiled_graph()
    result = graph.invoke({"output_text": output_text, "original_prompt": original_prompt})
    return result["verdict"]
