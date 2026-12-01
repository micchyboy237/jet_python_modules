from typing import Optional

from jet.adapters.llama_cpp.config import LLM_MODEL_LG
from jet.adapters.llama_cpp.llm_utils import chat
from rich.console import Console
from turftopic.analyzers.base import Analyzer

console = Console()

# Custom prompt to encourage multi-aspect naming
MULTI_ASPECT_NAMER_PROMPT = """
You will be tasked with naming a topic based on its keywords and representative documents.
Instead of a single generic label, identify 2 or 3 distinct key aspects or themes present in the data.
Return these aspects as a single string separated by commas.
Example: "Office Lady, Business Meeting, Late Night"
Do NOT include any other text, explanations, or numbering. Just the comma-separated aspects.

The topic is described by the following set of keywords: {keywords}.
"""


class LlamaCppAnalyzer(Analyzer):
    """Analyze topic model with a local Llama.cpp LLM server."""

    def __init__(
        self,
        model_name: str = LLM_MODEL_LG,
        context: Optional[str] = None,
        use_summaries: bool = False,
        system_prompt: Optional[str] = None,
        summary_prompt: Optional[str] = None,
        namer_prompt: Optional[str] = None,
        description_prompt: Optional[str] = None,
    ):
        self.model_name = model_name
        # Use our custom multi-aspect prompt by default unless overridden
        self.system_prompt = system_prompt or self.system_prompt
        self.summary_prompt = summary_prompt or self.summary_prompt
        self.namer_prompt = namer_prompt or MULTI_ASPECT_NAMER_PROMPT
        self.description_prompt = description_prompt or self.description_prompt
        self.use_summaries = use_summaries
        self.context = context
        console.log(
            f"[dim]Initialized LlamaCppAnalyzer with model: {self.model_name}[/dim]"
        )

    def generate_text(self, prompt: str) -> str:
        """Generates response to a given prompt using local Llama.cpp server."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        console.log(
            f"[dim]Generating text for prompt length: {len(prompt)} chars[/dim]"
        )
        try:
            result = chat(
                prompt_or_messages=messages,
                model=self.model_name,
                max_tokens=512,
                temperature=0.1,  # Keep low for consistent formatting
            )
            content = result.content.strip()
            console.log(f"[dim]Generated text length: {len(content)} chars[/dim]")
            return content
        except Exception as e:
            console.print(
                f"[bold red]✗ Error in LlamaCppAnalyzer.generate_text:[/bold red] {e}"
            )
            raise

    def name_topic(
        self,
        keywords: list[str],
        documents: Optional[list] = None,
    ) -> str:
        """Names one topic based on top descriptive aspects, returning comma-separated values."""
        _keys = ", ".join(keywords)
        prompt = self.namer_prompt.format(keywords=_keys)

        if documents:
            prompt += self.template_documents(documents)
        if self.context:
            from turftopic.analyzers.base import CONTEXT_TEMPLATE

            prompt += CONTEXT_TEMPLATE.format(context=self.context)

        raw_name = self.generate_text(prompt)

        # Post-processing to clean up LLM output
        # Remove quotes, newlines, and extra spaces
        cleaned_name = (
            raw_name.replace('"', "").replace("'", "").replace("\n", " ").strip()
        )

        # Ensure it doesn't end with a comma
        if cleaned_name.endswith(","):
            cleaned_name = cleaned_name[:-1].strip()

        return cleaned_name
