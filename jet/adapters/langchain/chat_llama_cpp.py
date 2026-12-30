"""LangChain wrappers for local llama.cpp servers using existing jet adapters."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Callable, Iterator, List, Optional, Sequence

from jet.adapters.llama_cpp.config import LLM_BASE_URL, LLM_MODEL_LG
from jet.adapters.llama_cpp.factory import get_async_llm_client, get_llm_client
from jet.adapters.llama_cpp.llm_utils import achat as jet_achat

# Reuse the high-level utilities that handle structured output, tools, and extra_body
from jet.adapters.llama_cpp.llm_utils import chat as jet_chat
from jet.libs.llama_cpp.usage.chat_stream_types import StreamCompletionResult
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

logger = logging.getLogger(__name__)


class LlamaCppChatModel(BaseChatModel):
    """
    A LangChain Chat Model wrapper for local llama.cpp servers.

    This class extends BaseChatModel but delegates inference to
    jet.adapters.llama_cpp.llm_utils to leverage:
    - Advanced structured output (Pydantic/JSON Schema/Grammar)
    - Native tool calling support
    - Optimized extra_body parameter handling (top_k, min_p, etc.)
    """

    base_url: str = LLM_BASE_URL
    model_name: str = LLM_MODEL_LG
    api_key: str = "not-needed"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.1
    min_p: float = 0.0
    enable_thinking: bool = False

    # Private attributes for clients
    _client: Any = None
    _async_client: Any = None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._client = get_llm_client(base_url=self.base_url, api_key=self.api_key)
        self._async_client = get_async_llm_client(
            base_url=self.base_url, api_key=self.api_key
        )

    @property
    def _llm_type(self) -> str:
        return "llama-cpp-local"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> Runnable:
        """Bind tools to the model for tool calling."""
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted_tools, tool_choice=tool_choice, **kwargs)

    def _resolve_tool_choice(
        self, tool_choice: Any, tools: Optional[List[dict]] = None
    ) -> Any:
        """Translate LangChain tool_choice to llama.cpp compatible format."""
        if tool_choice == "any":
            # llama.cpp doesn't support "any".
            # If we have tools, pick the first one to force a call.
            # Otherwise, fall back to "auto".
            if tools and len(tools) > 0:
                first_tool_name = tools[0].get("function", {}).get("name") or tools[
                    0
                ].get("name")
                if first_tool_name:
                    return {"type": "function", "function": {"name": first_tool_name}}
            return "auto"
        return tool_choice

    def _convert_messages_to_jet_format(
        self, messages: List[BaseMessage]
    ) -> list[dict]:
        """Convert LangChain messages to the format expected by jet_chat."""
        jet_messages = []
        for msg in messages:
            role = "user"
            if isinstance(msg, SystemMessage):
                role = "system"
            elif isinstance(msg, AIMessage):
                role = "assistant"

            # Handle simple text content for now
            content = msg.content
            if isinstance(content, list):
                # Extract text parts if it's a complex content block
                text_parts = [
                    p
                    for p in content
                    if isinstance(p, str)
                    or (isinstance(p, dict) and p.get("type") == "text")
                ]
                content = " ".join(
                    [p if isinstance(p, str) else p.get("text", "") for p in text_parts]
                )

            jet_messages.append({"role": role, "content": content})
        return jet_messages

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate a response using jet.adapters.llama_cpp.llm_utils.chat"""

        jet_messages = self._convert_messages_to_jet_format(messages)

        # Prepare extra_body_params for llama.cpp specific settings
        extra_body_params = {}
        if self.top_k != 40:
            extra_body_params["top_k"] = self.top_k
        if self.min_p > 0.0:
            extra_body_params["min_p"] = self.min_p
        if self.repeat_penalty != 1.1:
            extra_body_params["repeat_penalty"] = self.repeat_penalty

        # Extract tools and tool_choice from kwargs (passed via bind_tools)
        tools = kwargs.pop("tools", None)
        tool_choice = kwargs.pop("tool_choice", None)

        # Resolve tool_choice compatibility
        resolved_tool_choice = self._resolve_tool_choice(tool_choice, tools)

        try:
            # Delegate to jet_chat which handles streaming, tools, and structured output internally
            result: StreamCompletionResult = jet_chat(
                prompt_or_messages=jet_messages,
                model=self.model_name,
                client=self._client,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens
                if self.max_tokens is not None
                else kwargs.pop("max_tokens", 16384),
                stop=stop,
                extra_body_params=extra_body_params if extra_body_params else None,
                enable_thinking=self.enable_thinking,
                # Pass through resolved tools and choice
                tools=tools,
                tool_choice=resolved_tool_choice,
            )

            ai_message = AIMessage(content=result.content)
            generation_info = {}
            if result.usage:
                generation_info["usage"] = result.usage

            # If there were tool calls, attach them to the message
            if result.tool_calls:
                ai_message.tool_calls = [
                    {"name": tc.name, "args": tc.arguments, "id": tc.id}
                    for tc in result.tool_calls
                ]

            generation = ChatGeneration(
                message=ai_message, generation_info=generation_info
            )
            return ChatResult(generations=[generation])

        except Exception as e:
            logger.error(f"Error generating chat completion via jet_utils: {e}")
            raise

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Async generate a response using jet.adapters.llama_cpp.llm_utils.achat"""

        jet_messages = self._convert_messages_to_jet_format(messages)

        extra_body_params = {}
        if self.top_k != 40:
            extra_body_params["top_k"] = self.top_k
        if self.min_p > 0.0:
            extra_body_params["min_p"] = self.min_p
        if self.repeat_penalty != 1.1:
            extra_body_params["repeat_penalty"] = self.repeat_penalty

        tools = kwargs.pop("tools", None)
        tool_choice = kwargs.pop("tool_choice", None)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice, tools)

        try:
            result: StreamCompletionResult = await jet_achat(
                prompt_or_messages=jet_messages,
                model=self.model_name,
                client=self._async_client,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens
                if self.max_tokens is not None
                else kwargs.pop("max_tokens", 16384),
                stop=stop,
                extra_body_params=extra_body_params if extra_body_params else None,
                enable_thinking=self.enable_thinking,
                tools=tools,
                tool_choice=resolved_tool_choice,
            )

            ai_message = AIMessage(content=result.content)
            generation_info = {}
            if result.usage:
                generation_info["usage"] = result.usage

            if result.tool_calls:
                ai_message.tool_calls = [
                    {"name": tc.name, "args": tc.arguments, "id": tc.id}
                    for tc in result.tool_calls
                ]

            generation = ChatGeneration(
                message=ai_message, generation_info=generation_info
            )
            return ChatResult(generations=[generation])

        except Exception as e:
            logger.error(f"Error async generating chat completion via jet_utils: {e}")
            raise

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """
        Note: jet_chat handles streaming internally for accumulation,
        but for LangChain streaming we typically need chunk-by-chunk yielding.

        For now, this falls back to non-streaming generation via _generate
        to ensure compatibility with jet_utils' robust tool/structured output handling.
        True streaming with jet_utils would require exposing the internal stream iterator.
        """
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        generation = result.generations[0]
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=generation.message.content)
        )

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Async stream fallback."""
        result = await self._agenerate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )
        generation = result.generations[0]
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=generation.message.content)
        )
