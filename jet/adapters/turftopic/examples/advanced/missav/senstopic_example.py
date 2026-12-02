# jet_python_modules/jet/adapters/turftopic/examples/missav/senstopic_example.py

from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav.config import (
    corpus,
    entity_free_vectorizer,
)
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_topic_doc_counts,
    print_resource_links,
    save_df,
    save_json,
    setup_output_dir,
)
from turftopic import SensTopic

# Setup Output
OUTPUT_DIR = setup_output_dir(__file__)

encoder = LlamaCppEncoder()
model = SensTopic(
    n_components="auto",
    encoder=encoder,
    vectorizer=entity_free_vectorizer,
    sparsity=1.0,
    random_state=42,
)

console.print("[bold cyan]Fitting SensTopic (Nouns Only, No Entities)...[/bold cyan]")
document_topic_matrix = model.fit_transform(corpus)

auto_topics = len(model.components_)
console.print(f"\nAutomatically discovered {auto_topics} topics.")

topics = model.get_topics(top_k=5)
doc_counts = get_topic_doc_counts(model)
topic_data = [
    {
        "topic_id": t[0],
        "keywords": [w[0] for w in t[1]],
        "doc_count": doc_counts.get(t[0], 0),
    }
    for t in topics
]
save_json(topic_data, OUTPUT_DIR, "topics.json")

console.print("[bold cyan]\nDiscovered Topics:[/bold cyan]")
model.print_topics(top_k=5)

try:
    console.print("[bold cyan]\nGenerating Topic Decay Plot...[/bold cyan]")
    model.plot_topic_decay()
except Exception as e:
    console.print(f"[red]Could not plot decay: {e}[/red]")

console.print("[bold cyan]\nAnalyzing topics with local LLM...[/bold cyan]")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
df_analysis = analysis.to_df()
df_analysis["doc_count"] = df_analysis.index.map(lambda x: doc_counts.get(x, 0))
save_df(df_analysis, OUTPUT_DIR, "llm_analysis")

console.print(df_analysis)

print_resource_links(OUTPUT_DIR)
