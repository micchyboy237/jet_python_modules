import json
import shutil
from pathlib import Path

from jet.adapters.llama_cpp.config import LLM_MODEL_LG
from jet.adapters.unstructured.document_parser import parse_document
from rich.console import Console

console = Console()

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

file_path = "/Users/jethroestrada/Desktop/External_Projects/AI/examples/Agent_Memory_Techniques/all_techniques/23_memory_with_tools/memory_with_tools.ipynb"

model = LLM_MODEL_LG
max_tokens = 200
overlap_tokens = 50

parsed_result = parse_document(
    file_path,
    chunk_max_tokens=max_tokens,
    chunk_overlap_tokens=overlap_tokens,
    model=LLM_MODEL_LG,
)

elements = parsed_result.pop("elements")
chunks = parsed_result.pop("chunks")

console.print(f"[green]✓ Parsed {len([elements])} elements[/green]")

elements_path = OUTPUT_DIR / "elements.json"
with open(elements_path, "w", encoding="utf-8") as f:
    json.dump(elements, f, indent=2, ensure_ascii=False)
console.print(
    f"[bold green]✓ Saved {len(elements)} elements to [/bold green]"
    f"[link=file://{elements_path}]{elements_path.name}[/link]"
)

chunks_path = OUTPUT_DIR / "chunks.json"
with open(chunks_path, "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)
console.print(
    f"[bold green]✓ Saved {len(chunks)} chunks to [/bold green]"
    f"[link=file://{chunks_path}]{chunks_path.name}[/link]"
)

parsed_result_path = OUTPUT_DIR / "parsed_result.json"
with open(parsed_result_path, "w", encoding="utf-8") as f:
    json.dump(parsed_result, f, indent=2, ensure_ascii=False)
console.print(
    f"[bold green]✓ Saved parsed_result to [/bold green]"
    f"[link=file://{parsed_result_path}]{parsed_result_path.name}[/link]"
)
