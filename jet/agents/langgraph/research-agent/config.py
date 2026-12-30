import os
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# LLM Configuration
# Using Claude Sonnet 4 for workers (efficiency) and Opus 4 for planner (reasoning)
PLANNER_LLM = ChatAnthropic(model="claude-opus-4-20250514", temperature=0.2)
WORKER_LLM = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.3)
SYNTHESIZER_LLM = ChatAnthropic(model="claude-opus-4-20250514", temperature=0.1)

# Research Constraints
MAX_ITERATIONS = 3
MAX_SUBAGENTS_PER_ROUND = 10
SEARCH_RESULTS_PER_QUERY = 5
MAX_SEARCH_ITERATIONS_PER_SUBAGENT = 3

# Quality Thresholds
MIN_SOURCE_QUALITY_SCORE = 0.6
