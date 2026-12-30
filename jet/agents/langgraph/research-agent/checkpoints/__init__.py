from langgraph.checkpoint.memory import MemorySaver
# For production, uncomment and configure:
# from langgraph.checkpoint.postgres import PostgresSaver

def get_checkpointer():
    """
    Returns the checkpointer instance.
    Use MemorySaver for dev/testing, PostgresSaver for production.
    """
    return MemorySaver()

    # Production Example:
    # connection_string = "postgresql://user:pass@localhost:5432/langgraph"
    # return PostgresSaver.from_conn_string(connection_string)
