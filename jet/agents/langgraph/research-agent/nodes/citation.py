from langchain_core.messages import SystemMessage, HumanMessage
from config import SYNTHESIZER_LLM
from state import ResearchState

def citation_agent(state: ResearchState) -> dict:
    """
    CITATION AGENT: Adds inline citations to the final report.
    """
    report = state["final_report"]
    all_citations = []

    # Gather all sources from completed sections
    for section in state["completed_sections"]:
        for url in section.sources:
            all_citations.append({
                "url": url,
                "section": section.section_title
            })

    citation_prompt = f"""
    Add inline citations to the following report using the provided sources.
    Format: [Statement] (Source: URL)

    Report:
    {report}

    Available Sources:
    {all_citations}
    """

    cited_report = SYNTHESIZER_LLM.invoke(citation_prompt)

    print("📚 [Citation Agent] Citations added.")

    return {
        "final_report": cited_report.content,
        "citations": all_citations,
        "status": "complete"
    }
