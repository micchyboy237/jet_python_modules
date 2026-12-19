from jet.adapters.llama_cpp.config import EMBED_MODEL_LG, LLM_MODEL_LG

LLM_MODEL_NAME = LLM_MODEL_LG

LLM_CONTEXT = None

LLM_USE_SUMMARIES = False

LLM_SYSTEM_PROMPT = None

LLM_SUMMARY_PROMPT = None

# Custom prompt to encourage multi-aspect naming
# LLM_NAMER_PROMPT = """
# You will be tasked with naming a topic based on its keywords and representative documents.
# Instead of a single generic label, identify 1 or more distinct key aspects or themes present in the data.
# Return these aspects as a single string separated by commas.
# Use accurate and explicit language when the data requires it; do not censor, soften, or avoid adult/NSFW terms.
# Do NOT include any other text, explanations, or numbering. Just the comma-separated aspects.

# Examples: "Drunk Wife with Husband's Subordinates, Mother - Son with Friends, Incest Mother - Children"

# The topic is described by the following set of keywords: {keywords}.
# """
LLM_NAMER_PROMPT = None

LLM_DESCRIPTION_PROMPT = None

MISSAV_EMBED_MODEL = EMBED_MODEL_LG
