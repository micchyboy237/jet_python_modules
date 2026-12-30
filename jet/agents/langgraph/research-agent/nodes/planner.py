from langchain_core.messages import SystemMessage, HumanMessage
from config import PLANNER_LLM, MAX_SUBAGENTS_PER_ROUND
from state import ResearchState, ResearchSection
from pydantic import BaseModel, Field
from typing import List

class PlanOutput(BaseModel):
    plan_summary: str
    sections: List[ResearchSection]

def lead_researcher_planner(state: ResearchState) -> dict:
    """
    ORCHESTRATOR: Analyzes query and creates research plan.
    Decomposes complex queries into parallelizable subtasks.
    """
    query = state["user_query"]

    structured_llm = PLANNER_LLM.with_structured_output(PlanOutput)

    response = structured_llm.invoke([
        SystemMessage(content="""
        You are an expert Research Planner. Your goal is to break down complex user queries
        into independent, parallelizable research sections.

        Guidelines:
        1. Simple fact-finding: 1 section.
        2. Comparisons: 2-4 sections.
        3. Complex topics: Up to 10 sections.
        4. Ensure sections do not overlap significantly.
        5. Write specific, narrow search queries for each section.
        """),
        HumanMessage(content=f"User Query: {query}")
    ])

    # Enforce max subagents limit
    sections = response.sections[:MAX_SUBAGENTS_PER_ROUND]

    print(f"📋 [Planner] Created plan with {len(sections)} sections.")

    return {
        "research_plan": response.plan_summary,
        "sections": sections,
        "iteration_count": 1,
        "max_iterations": 3, # Default, can be overridden
        "status": "researching",
        "completed_sections": [] # Initialize empty list for reducer
    }
