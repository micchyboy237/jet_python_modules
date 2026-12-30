from langchain_core.messages import SystemMessage, HumanMessage
from config import SYNTHESIZER_LLM
from state import ResearchState

def synthesize_results(state: ResearchState) -> dict:
    """
    SYNTHESIZER: Combines subagent outputs.
    Decides if another research iteration is needed.
    """
    completed = state["completed_sections"]

    if not completed:
        return {"needs_more_research": False, "status": "complete"}

    # Format findings
    findings_text = "\n\n".join([
        f"### {s.section_title}\n{s.findings}"
        for s in completed
    ])

    synthesis_prompt = f"""
    Create a comprehensive research report based on these sections:

    {findings_text}

    Integrate insights, resolve contradictions, and highlight key takeaways.
    """

    report_response = SYNTHESIZER_LLM.invoke(synthesis_prompt)

    # Decision Logic: Do we need more research?
    decision_prompt = f"""
    Review this draft report. Are there significant gaps or unanswered aspects of the original query: "{state['user_query']}"?

    Respond with JSON: {"needs_more_research": bool, "reason": str}
    """

    # In prod, use structured output
    decision_response = SYNTHESIZER_LLM.invoke(decision_prompt)
    needs_more = "gap" in decision_response.content.lower() or "missing" in decision_response.content.lower()

    # Enforce max iterations
    if state["iteration_count"] >= state["max_iterations"]:
        needs_more = False

    print(f"🔄 [Synthesizer] Iteration {state['iteration_count']}. More research needed: {needs_more}")

    return {
        "final_report": report_response.content if not needs_more else None,
        "needs_more_research": needs_more,
        "iteration_count": state["iteration_count"] + 1,
        "status": "planning" if needs_more else "citing"
    }

def should_continue_research(state: ResearchState) -> str:
    """Conditional Edge Router"""
    if state["needs_more_research"]:
        return "lead_researcher_planner"
    else:
        return "citation_agent"
