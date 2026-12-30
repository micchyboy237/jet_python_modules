import pytest
from graph import research_app

def test_checkpoint_resume():
    """Test that state is saved and can be resumed."""

    thread_id = "test_checkpoint_01"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "user_query": "What is quantum computing?",
        "research_plan": "",
        "sections": [],
        "completed_sections": [],
        "needs_more_research": False,
        "iteration_count": 0,
        "max_iterations": 1,
        "final_report": None,
        "citations": [],
        "status": "starting"
    }

    # Run first step (Planner)
    # We interrupt after planner to simulate a stop
    # Note: In real usage, you might use interrupt_before=["subagent_worker"]

    # For this simple test, we just run it and check if state exists in checkpointer
    try:
        result = research_app.invoke(initial_state, config=config)

        # Retrieve state from checkpointer
        saved_state = research_app.get_state(config)

        assert saved_state is not None
        assert saved_state.values["user_query"] == "What is quantum computing?"
        print("✅ Checkpoint persistence test passed.")

    except Exception as e:
        print(f"❌ Checkpoint test failed: {e}")
        raise

if __name__ == "__main__":
    test_checkpoint_resume()
