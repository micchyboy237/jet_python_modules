import pytest
from graph import research_app
from state import ResearchState

def test_parallel_dispatch():
    """Test that multiple subagents are dispatched and results merged."""

    initial_state = {
        "user_query": "Compare Python vs Java performance",
        "research_plan": "",
        "sections": [
            {"title": "Python Speed", "query": "python execution speed benchmarks", "description": "Analyze Python speed"},
            {"title": "Java Speed", "query": "java execution speed benchmarks", "description": "Analyze Java speed"}
        ],
        "completed_sections": [],
        "needs_more_research": False,
        "iteration_count": 1,
        "max_iterations": 1,
        "final_report": None,
        "citations": [],
        "status": "researching"
    }

    # Run graph
    config = {"configurable": {"thread_id": "test_parallel_01"}}
    final_state = research_app.invoke(initial_state, config=config)

    # Assertions
    assert final_state["status"] == "complete"
    assert len(final_state["completed_sections"]) == 2
    assert final_state["final_report"] is not None
    print("✅ Parallel dispatch test passed.")

if __name__ == "__main__":
    test_parallel_dispatch()
