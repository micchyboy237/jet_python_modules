from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from state import ResearchState
from nodes.planner import lead_researcher_planner
from nodes.worker import subagent_worker
from nodes.synthesizer import synthesize_results, should_continue_research
from nodes.citation import citation_agent
from checkpoints import get_checkpointer

def assign_subagents(state: ResearchState):
    """
    Parallel Dispatch: Creates worker instances via Send API.
    Each section gets its own isolated subagent execution.
    """
    sends = []
    for section in state["sections"]:
        sends.append(
            Send(
                node="subagent_worker",
                arg={"section": section}
            )
        )
    return sends

def build_research_graph():
    workflow = StateGraph(ResearchState)

    # Add Nodes
    workflow.add_node("lead_researcher_planner", lead_researcher_planner)
    workflow.add_node("subagent_worker", subagent_worker)
    workflow.add_node("synthesize_results", synthesize_results)
    workflow.add_node("citation_agent", citation_agent)

    # Define Edges
    workflow.add_edge(START, "lead_researcher_planner")

    # Planner -> Dynamic Subagents (Parallel)
    workflow.add_conditional_edges(
        "lead_researcher_planner",
        assign_subagents,
        ["subagent_worker"]
    )

    # Subagents -> Synthesizer
    workflow.add_edge("subagent_worker", "synthesize_results")

    # Synthesizer -> Planner (if more research needed) OR Citation Agent
    workflow.add_conditional_edges(
        "synthesize_results",
        should_continue_research,
        {
            "lead_researcher_planner": "lead_researcher_planner",
            "citation_agent": "citation_agent"
        }
    )

    # Citation Agent -> End
    workflow.add_edge("citation_agent", END)

    # Compile with Checkpointer
    checkpointer = get_checkpointer()
    return workflow.compile(checkpointer=checkpointer)

# Global instance
research_app = build_research_graph()
