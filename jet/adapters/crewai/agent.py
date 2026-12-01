"""Custom CrewAI Agent adapter for Jet's llama.cpp utilities.

This module provides a JetAgent class that implements the CrewAI BaseAgent interface
by leveraging the standard CrewAI Agent execution flow but defaulting to JetLLM
for local llama.cpp model support.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Sequence

from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.agents.agent_executor import AgentExecutor
from crewai.tools.base_tool import BaseTool
from crewai.utilities.i18n import I18N
from jet.adapters.crewai.llm import JetLLM

if TYPE_CHECKING:
    from crewai.crew import Crew
    from crewai.mcp.config import MCPServerConfig
    from crewai.task import Task

logger = logging.getLogger(__name__)


class JetAgent(BaseAgent):
    """CrewAI Agent adapter for Jet's llama.cpp utilities.

    This class implements the BaseAgent interface by using the standard
    AgentExecutor but defaults to JetLLM for model inference. This allows
    agents to use local llama.cpp models via the Jet infrastructure.
    """

    def __init__(
        self,
        role: str,
        goal: str,
        backstory: str,
        llm: Any | None = None,
        tools: list[BaseTool] | None = None,
        function_calling_llm: Any | None = None,
        max_iter: int = 25,
        max_rpm: int | None = None,
        max_tokens: int | None = None,
        verbose: bool = False,
        allow_delegation: bool = False,
        cache: bool = True,
        cache_handler: Any | None = None,
        i18n: I18N | None = None,
        crew: Crew | None = None,
        embedder_config: dict[str, Any] | None = None,
        knowledge_sources: list[Any] | None = None,
        knowledge_storage: Any | None = None,
        apps: list[str] | None = None,
        mcps: list[str | MCPServerConfig] | None = None,
        memory: Any | None = None,
        planning: bool = False,
        **kwargs: Any,
    ) -> None:
        # Default to JetLLM if no LLM is provided
        if llm is None:
            # You might want to make the model name configurable via env or kwargs
            model_name = kwargs.pop("model", "qwen3.5-uncensored:2b")
            llm = JetLLM(model=model_name, **kwargs)

        # Initialize base attributes manually since we're not calling super().__init__ directly
        # due to the complex validation in BaseAgent. Instead, we'll set attributes and let
        # Pydantic handle validation if we were using model_validate, but here we construct.

        # To properly integrate with CrewAI's internal state management, it's often safer
        # to use the standard Agent class and just swap the LLM. However, since we must
        # implement BaseAgent, we will instantiate an internal AgentExecutor or rely on
        # the standard Agent's logic if possible.

        # Actually, the cleanest way in CrewAI to customize an agent is to inherit from
        # the concrete Agent class if possible. But if we must stick to BaseAgent, we
        # need to implement all abstract methods.

        # Let's try to initialize as a standard Pydantic model first
        init_data = {
            "role": role,
            "goal": goal,
            "backstory": backstory,
            "llm": llm,
            "tools": tools or [],
            "max_iter": max_iter,
            "max_rpm": max_rpm,
            "max_tokens": max_tokens,
            "verbose": verbose,
            "allow_delegation": allow_delegation,
            "cache": cache,
            "cache_handler": cache_handler,
            "i18n": i18n or I18N(),
            "crew": crew,
            "knowledge_sources": knowledge_sources,
            "knowledge_storage": knowledge_storage,
            "apps": apps,
            "mcps": mcps,
            "memory": memory,
        }

        # Filter out None values for cleaner init
        clean_init_data = {k: v for k, v in init_data.items() if v is not None}

        # Use model_validate to trigger all validators and private attr setup
        super().__init__(**clean_init_data)

        # Create the agent executor
        self.create_agent_executor(tools=self.tools)

    def execute_task(
        self,
        task: Task,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> str:
        """Execute a task using the agent's executor."""
        if self.agent_executor is None:
            raise RuntimeError("Agent executor not initialized")

        # Prepare tools for this specific task execution
        execution_tools = tools or self.tools or []

        # Execute the task
        result = self.agent_executor.execute(
            task=task,
            context=context,
            tools=execution_tools,
        )

        return result

    async def aexecute_task(
        self,
        task: Task,
        context: str | None = None,
        tools: list[BaseTool] | None = None,
    ) -> str:
        """Asynchronously execute a task using the agent's executor."""
        if self.agent_executor is None:
            raise RuntimeError("Agent executor not initialized")

        # Prepare tools for this specific task execution
        execution_tools = tools or self.tools or []

        # Execute the task
        result = await self.agent_executor.aexecute(
            task=task,
            context=context,
            tools=execution_tools,
        )

        return result

    def create_agent_executor(self, tools: list[BaseTool] | None = None) -> None:
        """Create an agent executor for this agent."""
        self.agent_executor = AgentExecutor(agent=self, tools=tools or self.tools)

    def get_delegation_tools(self, agents: Sequence[BaseAgent]) -> list[BaseTool]:
        """Get tools for delegating tasks to other agents."""
        from crewai.tools.agent_tools import AgentTools

        agent_tools_instance = AgentTools(agents=list(agents))
        return agent_tools_instance.tools()

    def get_platform_tools(self, apps: list[str]) -> list[BaseTool]:
        """Get platform tools for specified applications."""
        # Placeholder implementation - in a real scenario, this would fetch
        # specific tools from the CrewAI platform based on app names
        logger.warning(
            f"Platform tools requested for apps: {apps}, but not implemented in JetAgent"
        )
        return []

    def get_mcp_tools(self, mcps: list[str | MCPServerConfig]) -> list[BaseTool]:
        """Get MCP tools for specified MCP server references."""
        # Placeholder implementation - in a real scenario, this would connect
        # to MCP servers and retrieve tools
        logger.warning(
            f"MCP tools requested for servers: {mcps}, but not implemented in JetAgent"
        )
        return []

    def get_output_converter(self, llm: Any, model: type, instructions: str):
        """Get the converter class for creating JSON/Pydantic outputs."""
        from crewai.utilities.converter import Converter

        return Converter(
            llm=llm,
            text="",  # Will be filled during execution
            model=model,
            instructions=instructions,
        )


# Alias for compatibility
Agent = JetAgent
