from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav.config import corpus
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_topic_doc_counts,
    print_resource_links,
    save_json,
    setup_output_dir,
)
from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer
from rich.table import Table  # Import Table
from turftopic import KeyNMF

OUTPUT_DIR = setup_output_dir(__file__)

encoder = LlamaCppEncoder()
vectorizer = EntityFreeVectorizer()

model = KeyNMF(
    n_components=10,
    top_n=10,
    vectorizer=vectorizer,
    encoder=encoder,
    random_state=42,
)

console.print("[bold cyan]Fitting KeyNMF (Nouns Only, No Entities)...[/bold cyan]")
model.fit_transform(corpus)

topics = model.get_topics(top_k=5)

# PASS THE CORPUS HERE
doc_counts = get_topic_doc_counts(model, raw_documents=corpus)

topic_data = [
    {
        "topic_id": t[0],
        "keywords": [w[0] for w in t[1]],
        "doc_count": doc_counts.get(t[0], 0),
    }
    for t in topics
]

save_json(topic_data, OUTPUT_DIR, "topics.json")

# --- Custom Print with Doc Counts ---
table = Table(title="Topics with Document Counts")
table.add_column("Topic ID", justify="right", style="cyan")
table.add_column("Doc Count", justify="center", style="magenta")
table.add_column("Keywords", style="green")

for t in topic_data:
    table.add_row(str(t["topic_id"]), str(t["doc_count"]), ", ".join(t["keywords"]))

console.print(table)
# --------------------------

print_resource_links(OUTPUT_DIR)
