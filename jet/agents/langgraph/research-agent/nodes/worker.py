from langchain_core.messages import SystemMessage, HumanMessage
from config import WORKER_LLM, MAX_SEARCH_ITERATIONS_PER_SUBAGENT, SEARCH_RESULTS_PER_QUERY
from state import SubagentState, ResearchSection, SubagentResult
from tools.search import web_search_tool
from tools.evaluation import evaluate_source_quality

def subagent_worker(state: dict) -> dict:
    """
    WORKER: Independently researches assigned section.
    Performs iterative search and synthesis.
    """
    # Extract task from state (passed via Send API)
    section: ResearchSection = state["section"]

    print(f"🤖 [Worker] Starting research on: '{section.title}'")

    search_results = []
    current_query = section.query

    # Iterative Search Loop
    for i in range(MAX_SEARCH_ITERATIONS_PER_SUBAGENT):
        results = web_search_tool(current_query, num_results=SEARCH_RESULTS_PER_QUERY)
        search_results.extend(results)

        # Interleaved Thinking: Evaluate if more search is needed
        evaluation_prompt = f"""
        Current Query: {current_query}
        Goal: {section.description}
        Found Results: {results[:2]}

        Do you have enough information? If not, provide a refined search query.
        Respond with JSON: {"has_enough_info": bool, "refined_query": str or null}
        """

        # Simplified LLM call for evaluation (in prod use structured output)
        eval_response = WORKER_LLM.invoke(evaluation_prompt)

        # Mock parsing for brevity - in prod use .with_structured_output
        if "yes" in eval_response.content.lower() or "enough" in eval_response.content.lower():
            break

        # Extract refined query (simple heuristic for demo)
        if "refined_query" in eval_response.content:
            # In real impl, parse JSON properly
            pass

    # Synthesize Findings
    synthesis_prompt = f"""
    Synthesize findings for: {section.title}
    Goal: {section.description}

    Sources:
    {str(search_results)}

    Provide a concise summary of key facts.
    """

    findings_response = WORKER_LLM.invoke(synthesis_prompt)

    # Process Sources
    unique_sources = list(set([r["url"] for r in search_results]))
    avg_quality = sum(evaluate_source_quality(r) for r in search_results) / len(search_results) if search_results else 0

    result = SubagentResult(
        section_title=section.title,
        findings=findings_response.content,
        sources=unique_sources,
        confidence_score=avg_quality
    )

    print(f"✅ [Worker] Completed: '{section.title}' (Confidence: {avg_quality:.2f})")

    # Return result in format expected by reducer (list)
    return {"completed_sections": [result]}
