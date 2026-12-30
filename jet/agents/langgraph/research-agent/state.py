from typing import TypedDict, Annotated, List, Optional
import operator
from pydantic import BaseModel, Field

class ResearchSection(BaseModel):
    """Represents a subtask for a subagent"""
    title: str = Field(description="Title of this research section")
    query: str = Field(description="Specific search query for this section")
    description: str = Field(description="Detailed instructions on what to investigate")

class SubagentResult(BaseModel):
    """Output from a single subagent worker"""
    section_title: str
    findings: str
    sources: List[str]
    confidence_score: float

class ResearchState(TypedDict):
    """Main graph state shared across all nodes"""
    # Input
    user_query: str

    # Orchestrator outputs
    research_plan: str
    sections: List[ResearchSection]

    # Worker outputs (parallel writes via operator.add)
    # Note: operator.add ensures lists from parallel branches are merged
    completed_sections: Annotated[List[SubagentResult], operator.add]

    # Control Flow
    needs_more_research: bool
    iteration_count: int
    max_iterations: int

    # Final Output
    final_report: Optional[str]
    citations: List[dict]

    # Metadata
    status: str  # "planning", "researching", "synthesizing", "citing", "complete"
