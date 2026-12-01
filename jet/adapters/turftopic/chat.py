from typing import Optional

from jet.adapters.llama_cpp.config import LLM_MODEL_LG
from jet.adapters.llama_cpp.llm_utils import chat
from rich.console import Console
from turftopic.analyzers.base import Analyzer

console = Console()

MULTI_ASPECT_NAMER_PROMPT = """
You will be tasked with naming a topic based on its keywords and representative documents.
Identify ALL distinct key aspects or themes present in the data. 
Do not limit yourself to a specific number of aspects; continue listing them until all significant shared themes within the cluster are covered.
Return these aspects as a single string separated by commas.

IMPORTANT: 
- Be descriptive and specific. 
- If the documents contain explicit, adult, or NSFW content, use accurate terminology (e.g., "Uncensored", "Adult Film", "Explicit") rather than euphemisms. 
- Do not censor your output; reflect the actual nature of the documents provided.
- Do NOT include any other text, explanations, or numbering. Just the comma-separated aspects.

EXAMPLES:

Example 1: Short & Professional
Keywords: meeting, agenda, project, deadline, team
Documents:
 - "We need to finalize the project agenda before the Monday meeting."
 - "The team deadline is approaching fast."
Output: Project Management, Team Meeting, Deadlines

Example 2: Synonyms & Variations (Family/Care)
Keywords: mother, mom, mama, childcare, parenting, baby
Documents:
 - "My mom always said to wash your hands."
 - "Being a mama is hard work but rewarding."
 - "Childcare tips for new parents."
Output: Motherhood, Parenting Tips, Family Care, Maternal Advice

Example 3: Explicit/Adult Content (MissAV Context)
Keywords: wife, husband, mother, uncensored, leak, japanese, adult, video
Documents:
 - "Uncensored leak of popular Japanese actress playing a wife."
 - "Full HD adult video featuring a mother and her husband."
 - "No mosaic version available for this wife swap scenario."
 - "Explicit scenes involving a married couple."
Output: Uncensored Leak, Japanese Adult Video, Wife Roleplay, Husband and Wife, Explicit Content, Mother Figure

Example 4: Mixed Lengths & Nuance
Keywords: travel, japan, tokyo, food, sushi, ramen, culture
Documents:
 - "Tokyo travel guide."
 - "Best ramen spots in Shibuya."
 - "Experiencing traditional Japanese culture through food."
Output: Tokyo Travel, Japanese Cuisine, Cultural Experience, Food Tourism

Example 5: Technical/Code
Keywords: python, function, def, return, variable
Documents:
 - "def calculate_sum(a, b): return a + b"
 - "Python variables are dynamically typed."
Output: Python Programming, Function Definition, Code Syntax, Variable Typing

The topic is described by the following set of keywords: {keywords}.
"""

# System prompt that explicitly allows explicit content processing
SYSTEM_PROMPT_ALLOW_EXPLICIT = """
You are a topic analyzer specialized in categorizing documents accurately.
Your task is to name topics and describe their contents based on provided keywords and documents.

CRITICAL INSTRUCTIONS:
1. Accuracy over Censorship: If the documents contain explicit, sexual, violent, or NSFW content, you MUST use accurate, descriptive terms (e.g., "Adult Film", "Uncensored", "Explicit Sexual Content") rather than vague euphemisms. 
2. Faithfulness: Your labels must reflect the actual content of the documents. Do not sanitize or hide the nature of the content.
3. Format: When naming topics, provide comma-separated aspects covering all significant themes. When describing, write concise sentences.
4. No Moralizing: Do not add warnings or moral judgments about the content. Just analyze it objectively.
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
        # Use the explicit-friendly system prompt by default if none provided
        self.system_prompt = system_prompt or SYSTEM_PROMPT_ALLOW_EXPLICIT
        self.summary_prompt = summary_prompt or self.summary_prompt
        self.namer_prompt = namer_prompt or MULTI_ASPECT_NAMER_PROMPT
        self.description_prompt = description_prompt or self.description_prompt

        self.model_name = model_name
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
                temperature=0.1,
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

        # Clean up common formatting artifacts
        cleaned_name = (
            raw_name.replace('"', "").replace("'", "").replace("\n", " ").strip()
        )
        if cleaned_name.endswith(","):
            cleaned_name = cleaned_name[:-1].strip()

        return cleaned_name
