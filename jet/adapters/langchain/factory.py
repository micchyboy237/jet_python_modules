from jet.adapters.langchain.chat_llama_cpp import ChatLlamaCpp
from jet.adapters.langchain.embed_llama_cpp import EmbedLlamaCpp
from jet.adapters.llama_cpp.config import EMBED_MODEL_LG


def get_chat_openai(**kwargs) -> ChatLlamaCpp:
    """Get a ChatLlamaCpp instance configured with jet defaults.

    Args:
        **kwargs: Additional arguments to pass to ChatLlamaCpp constructor.

    Returns:
        ChatLlamaCpp instance.
    """
    llm = ChatLlamaCpp(**kwargs)
    return llm


def get_openai_embeddings(embed_model: str = EMBED_MODEL_LG) -> EmbedLlamaCpp:
    """Get an EmbedLlamaCpp instance configured with jet defaults.

    Args:
        embed_model: The name of the embedding model to use. Defaults to EMBED_MODEL_LG from config.

    Returns:
        EmbedLlamaCpp instance.
    """
    # This call will now work because EmbedLlamaCpp is using Pydantic V2 ConfigDict
    return EmbedLlamaCpp(model_name=embed_model)
