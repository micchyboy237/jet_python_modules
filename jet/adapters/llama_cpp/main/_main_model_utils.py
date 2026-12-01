import json
import shutil
from pathlib import Path
from typing import Any, List

from jet.adapters.llama_cpp.model_utils import (
    check_endpoint_health,
    get_llama_cpp_candidate_urls,
    get_loaded_models,
    get_model_ctx_embd_size,
    get_models,
    is_host_available,
)
from rich.console import Console
from rich.table import Table

console = Console()

# Setup output directory
OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    console.print(f"[bold blue]{'=' * 60}[/bold blue]")
    console.print("[bold blue]Server Health Check & Model Discovery[/bold blue]")
    console.print(f"[bold blue]{'=' * 60}[/bold blue]")

    try:
        # First, show health check results
        urls = get_llama_cpp_candidate_urls()
        console.print(f"\n[bold]Checking {len(urls)} candidate host(s)...[/bold]\n")

        healthy_urls = []
        for url in urls:
            console.print(f"[cyan]→ Checking {url}[/cyan]")

            # Fast availability check
            is_available = is_host_available(url)
            if not is_available:
                console.print(f"  [red]✗ Host unreachable[/red]")
                continue

            # Detailed endpoint check
            health = check_endpoint_health(url)
            console.print(
                f"  Root endpoint: {'[green]✓[/green]' if health['root'] else '[red]✗[/red]'}"
            )
            console.print(
                f"  /v1/models: {'[green]✓[/green]' if health['v1_models'] else '[red]✗[/red]'}"
            )
            console.print(
                f"  /health: {'[green]✓[/green]' if health['health'] else '[yellow]N/A[/yellow]'}"
            )

            if health["v1_models"]:
                healthy_urls.append(url)
                console.print(f"  [green]✓ Host is healthy[/green]")
            else:
                console.print(f"  [red]✗ Host unhealthy (missing /v1/models)[/red]")

        console.print(
            f"\n[bold green]Found {len(healthy_urls)} healthy host(s)[/bold green]\n"
        )

        saved_files = []

        if not healthy_urls:
            console.print("  [yellow]⚠️ No healthy hosts found[/yellow]")
        else:
            # Fetch all models (loaded + available) from each healthy host
            all_loaded_models: List[dict[str, Any]] = []
            seen_ids: set[str] = set()

            # Collect all models across all hosts for type-based saving
            all_llm_models: List[dict[str, Any]] = []
            all_embed_models: List[dict[str, Any]] = []
            all_rerank_models: List[dict[str, Any]] = []

            def transform_all_model(model: dict[str, Any]) -> dict[str, Any]:
                """Transform model for 'all_*' files to include id, aliases, and status."""
                return {
                    "id": model.get("id", ""),
                    "aliases": model.get("aliases", []),
                    "status": model.get("status", {}),
                }

            def transform_active_model(model: dict[str, Any]) -> dict[str, Any]:
                """Transform model for 'active_*' files to include id, aliases, and meta."""
                return {
                    "id": model.get("id", ""),
                    "aliases": model.get("aliases", []),
                    "meta": model.get("meta", {}),
                }

            for url in healthy_urls:
                console.print(f"[cyan]Fetching models from {url}...[/cyan]")

                # Get all models (not just loaded)
                all_models_response = get_models(base_url=url)
                all_models = all_models_response["data"]

                # Categorize all available models by type
                for model in all_models:
                    model_type = model.get("model_type", "llm")
                    transformed = transform_all_model(model)
                    if model_type == "llm":
                        all_llm_models.append(transformed)
                    elif model_type == "embed":
                        all_embed_models.append(transformed)
                    elif model_type == "rerank":
                        all_rerank_models.append(transformed)

                # Track loaded models separately
                loaded_response = get_loaded_models(base_url=url)
                model_count = len(loaded_response["data"])
                console.print(f"  Found {model_count} loaded model(s)")

                for model in loaded_response["data"]:
                    if model["id"] not in seen_ids:
                        model["_source_url"] = url
                        all_loaded_models.append(model)
                        seen_ids.add(model["id"])

            # Save all available models by type
            if all_llm_models:
                all_llm_file = OUTPUT_DIR / "all_llm_models.json"
                with open(all_llm_file, "w") as f:
                    json.dump(all_llm_models, f, indent=2, default=str)
                saved_files.append(all_llm_file)

            if all_embed_models:
                all_embed_file = OUTPUT_DIR / "all_embed_models.json"
                with open(all_embed_file, "w") as f:
                    json.dump(all_embed_models, f, indent=2, default=str)
                saved_files.append(all_embed_file)

            if all_rerank_models:
                all_rerank_file = OUTPUT_DIR / "all_rerank_models.json"
                with open(all_rerank_file, "w") as f:
                    json.dump(all_rerank_models, f, indent=2, default=str)
                saved_files.append(all_rerank_file)

            total_count = len(all_loaded_models)
            console.print(f"\n[bold]Total unique loaded models: {total_count}[/bold]\n")

            if total_count > 0:
                # Create a table for better readability
                table = Table(
                    title="Loaded Models", show_header=True, header_style="bold magenta"
                )
                table.add_column("ID", style="cyan")
                table.add_column("Type", style="green")
                table.add_column("Context Size", style="blue")
                table.add_column("Train Context", style="blue")
                table.add_column("Embedding Size", style="blue")
                table.add_column("URL", style="yellow")

                for model in all_loaded_models:
                    model_id = model["id"]
                    model_type = model["model_type"]
                    source_url = model.get("_source_url", "N/A")

                    # Get context and embedding size
                    try:
                        ctx_embd_size = get_model_ctx_embd_size(
                            model_id, base_url=source_url
                        )
                        n_ctx = ctx_embd_size["ctx"]
                        n_ctx_train = ctx_embd_size["ctx_train"]
                        n_embd = ctx_embd_size["embd_dims"]
                    except ValueError as e:
                        console.print(
                            f"  [red]❌ Failed to get context/embedding size for {model_id}: {e}[/red]"
                        )
                        n_ctx = "N/A"
                        n_ctx_train = "N/A"
                        n_embd = "N/A"

                    table.add_row(
                        model_id,
                        model_type,
                        str(n_ctx),
                        str(n_ctx_train),
                        str(n_embd),
                        source_url,
                    )

                console.print(table)

                # Save loaded models by type
                llm_models = [
                    transform_active_model(m)
                    for m in all_loaded_models
                    if m["model_type"] == "llm"
                ]
                embed_models = [
                    transform_active_model(m)
                    for m in all_loaded_models
                    if m["model_type"] == "embed"
                ]
                rerank_models = [
                    transform_active_model(m)
                    for m in all_loaded_models
                    if m["model_type"] == "rerank"
                ]

                # Save LLM models
                if llm_models:
                    llm_file = OUTPUT_DIR / "active_llm_models.json"
                    with open(llm_file, "w") as f:
                        json.dump(llm_models, f, indent=2, default=str)
                    saved_files.append(llm_file)

                # Save Embed models
                if embed_models:
                    embed_file = OUTPUT_DIR / "active_embed_models.json"
                    with open(embed_file, "w") as f:
                        json.dump(embed_models, f, indent=2, default=str)
                    saved_files.append(embed_file)

                # Save Rerank models
                if rerank_models:
                    rerank_file = OUTPUT_DIR / "active_rerank_models.json"
                    with open(rerank_file, "w") as f:
                        json.dump(rerank_models, f, indent=2, default=str)
                    saved_files.append(rerank_file)

        # Log all saved files
        if saved_files:
            console.print(f"\n[bold blue]Saved files:[/bold blue]")
            for file_path in saved_files:
                console.print(
                    f"  • [link=file://{file_path.resolve()}]{file_path.name}[/link]"
                )

    except Exception as e:
        console.print(f"  [red]❌ Failed: {e}[/red]")
        import traceback

        console.print(traceback.format_exc())


if __name__ == "__main__":
    main()
