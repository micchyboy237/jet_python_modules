"""Custom CrewAI LLM adapter for Jet's llama.cpp utilities.

This module provides a JetLLM class that implements the CrewAI BaseLLM interface
by delegating to jet.adapters.llama_cpp.llm_utils. This allows CrewAI agents
to use local llama.cpp models via the Jet infrastructure.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from crewai.llms.base_llm import BaseLLM
from crewai.utilities.types import LLMMessage
from jet.adapters.llama_cpp.llm_utils import achat as jet_achat
from jet.adapters.llama_cpp.llm_utils import chat as jet_chat
from jet.libs.llama_cpp.usage.chat_stream_types import StreamCompletionResult

if TYPE_CHECKING:
    from crewai.agents.agent_builder.base_agent import BaseAgent
    from crewai.task import Task
    from crewai.tools.base_tool import BaseTool
    from pydantic import BaseModel

logger = logging.getLogger(__name__)


class JetLLM(BaseLLM):
    """CrewAI LLM adapter for Jet's llama.cpp utilities.

    This class implements the BaseLLM interface by calling jet_chat/jet_achat.
    It supports:
    - Sync and async calls
    - Tool calling (via tool_registry loop in llm_utils)
    - Structured output (via response_format)
    - Streaming (internal to llm_utils, returns final result to CrewAI)
    """

    llm_type: Literal["jet_llama_cpp"] = "jet_llama_cpp"

    def __init__(self, model: str, **kwargs: Any) -> None:
        # Extract relevant params for BaseLLM init
        init_kwargs = {
            "model": model,
            "temperature": kwargs.get("temperature"),
            "top_p": kwargs.get("top_p"),
            "max_tokens": kwargs.get("max_tokens")
            or kwargs.get("max_completion_tokens"),
            "stop": kwargs.get("stop") or kwargs.get("stop_sequences"),
            "seed": kwargs.get("seed"),
            "frequency_penalty": kwargs.get("frequency_penalty"),
            "presence_penalty": kwargs.get("presence_penalty"),
            "api_key": kwargs.get("api_key"),
            "base_url": kwargs.get("base_url") or kwargs.get("api_base"),
            "provider": kwargs.get("provider", "openai"),
        }

        # Filter out None values for cleaner init
        clean_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}

        super().__init__(**clean_kwargs)

        # Store additional llama.cpp specific params if needed,
        # though most are passed through dynamically in call()
        self.jet_params = {
            k: v
            for k, v in kwargs.items()
            if k not in clean_kwargs and k not in ["is_litellm", "custom_openai"]
        }

    def _convert_crewai_tools_to_jet(
        self, tools: list[dict[str, BaseTool]] | None
    ) -> list[dict[str, Any]] | None:
        """Convert CrewAI tool schemas to OpenAI-compatible format for llama.cpp."""
        if not tools:
            return None

        jet_tools = []
        for tool_dict in tools:
            # CrewAI tools often come as {"function_name": tool_instance} or similar
            # We need to extract the OpenAI schema.
            # Assuming tool_dict values are BaseTool instances or dicts with 'function' key

            if isinstance(tool_dict, dict):
                for name, tool_obj in tool_dict.items():
                    if hasattr(tool_obj, "to_openai_tool"):
                        jet_tools.append(tool_obj.to_openai_tool())
                    elif hasattr(tool_obj, "args_schema"):
                        # Basic fallback if to_openai_tool isn't available
                        schema = (
                            tool_obj.args_schema.model_json_schema()
                            if hasattr(tool_obj.args_schema, "model_json_schema")
                            else {}
                        )
                        jet_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "description": getattr(tool_obj, "description", ""),
                                    "parameters": schema,
                                },
                            }
                        )
                    else:
                        # If it's already a dict schema
                        if "function" in tool_dict:
                            jet_tools.append(tool_dict["function"])
            else:
                logger.warning(f"Unsupported tool format: {type(tool_dict)}")

        return jet_tools if jet_tools else None

    def _build_tool_registry(
        self, available_functions: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Map available_functions to a registry for jet_chat agentic loop."""
        return available_functions

    def call(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, BaseTool]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Task | None = None,
        from_agent: BaseAgent | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Synchronous call to the LLM using Jet's llama.cpp utils."""

        # Prepare messages
        if isinstance(messages, str):
            prompt_or_messages = messages
        else:
            prompt_or_messages = messages

        # Prepare tools
        jet_tools = self._convert_crewai_tools_to_jet(tools)
        tool_registry = self._build_tool_registry(available_functions)

        # Prepare response format
        response_format = None
        if response_model:
            response_format = response_model

        # Call jet_chat
        try:
            result: StreamCompletionResult = jet_chat(
                prompt_or_messages=prompt_or_messages,
                model=self.model,
                max_tokens=self.max_tokens or 16384,
                temperature=self.temperature if self.temperature is not None else 0.7,
                top_p=self.top_p if self.top_p is not None else 0.8,
                stop=self.stop_sequences if self.stop_sequences else None,
                tools=jet_tools,
                tool_registry=tool_registry,
                response_format=response_format,
                system_message=None,  # Handled in messages usually
                **self.jet_params,
            )

            # Handle structured output
            if result.structured and result.structured.success:
                return result.structured.parsed

            # Handle tool calls if no registry was provided (manual handling)
            if result.has_tool_calls and not tool_registry:
                return result.tool_calls

            # Return text content
            return result.content

        except Exception as e:
            logger.error(f"Error in JetLLM.call: {e}")
            raise

    async def acall(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, BaseTool]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Task | None = None,
        from_agent: BaseAgent | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Asynchronous call to the LLM using Jet's llama.cpp utils."""

        # Prepare messages
        if isinstance(messages, str):
            prompt_or_messages = messages
        else:
            prompt_or_messages = messages

        # Prepare tools
        jet_tools = self._convert_crewai_tools_to_jet(tools)
        tool_registry = self._build_tool_registry(available_functions)

        # Prepare response format
        response_format = None
        if response_model:
            response_format = response_model

        # Call jet_achat
        try:
            result: StreamCompletionResult = await jet_achat(
                prompt_or_messages=prompt_or_messages,
                model=self.model,
                max_tokens=self.max_tokens or 16384,
                temperature=self.temperature if self.temperature is not None else 0.7,
                top_p=self.top_p if self.top_p is not None else 0.8,
                stop=self.stop_sequences if self.stop_sequences else None,
                tools=jet_tools,
                tool_registry=tool_registry,
                response_format=response_format,
                system_message=None,
                **self.jet_params,
            )

            # Handle structured output
            if result.structured and result.structured.success:
                return result.structured.parsed

            # Handle tool calls if no registry was provided (manual handling)
            if result.has_tool_calls and not tool_registry:
                return result.tool_calls

            # Return text content
            return result.content

        except Exception as e:
            logger.error(f"Error in JetLLM.acall: {e}")
            raise


# Alias for compatibility
LLM = JetLLM
