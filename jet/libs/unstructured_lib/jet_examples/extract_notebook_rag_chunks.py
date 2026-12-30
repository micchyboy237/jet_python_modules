import json
import shutil
from pathlib import Path

from jet.code.notebook_extractor import convert_notebook_to_markdown
from jet.transformers.object import make_serializable
from rich.console import Console
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.md import partition_md

console = Console()

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

file_path = "/Users/jethroestrada/Desktop/External_Projects/AI/examples/Agent_Memory_Techniques/all_techniques/23_memory_with_tools/memory_with_tools.ipynb"

max_characters = 500
new_after_n_chars = 300
overlap = 50


# Step 0: Convert notebook to markdown
md_text = convert_notebook_to_markdown(file_path, cell_types=["markdown"])

# Save converted markdown text as actual markdown
md_text_path = OUTPUT_DIR / "md_text.md"
with open(md_text_path, "w", encoding="utf-8") as f:
    f.write(md_text)
console.print(
    f"[bold green]✓ Saved converted md_text to [/bold green]"
    f"[link=file://{md_text_path}]{md_text_path.name}[/link]"
)


# Step 1: Partition elements
elements = partition_md(text=md_text)

# Save elements
elements_path = OUTPUT_DIR / "elements.json"
with open(elements_path, "w", encoding="utf-8") as f:
    json.dump(make_serializable(elements), f, indent=2, ensure_ascii=False)
console.print(
    f"[bold green]✓ Saved {len(elements)} extracted elements to [/bold green]"
    f"[link=file://{elements_path}]{elements_path.name}[/link]"
)

# Step 2: Apply Chunking Strategy
# Now that we have proper Title/Narrative/Code elements, chunk_by_title will work
console.print("[bold yellow]Chunking by title...[/bold yellow]")
chunks = chunk_by_title(
    elements=elements,
    max_characters=max_characters,
    new_after_n_chars=new_after_n_chars,
    overlap=overlap,
)

chunks_path = OUTPUT_DIR / "chunks.json"
with open(chunks_path, "w", encoding="utf-8") as f:
    json.dump(make_serializable(chunks), f, indent=2, ensure_ascii=False)
console.print(
    f"[bold green]✓ Saved {len(chunks)} chunks to [/bold green]"
    f"[link=file://{chunks_path}]{chunks_path.name}[/link]"
)

# Step 3: Inspect chunk types
from collections import Counter

print(Counter(type(chunk) for chunk in chunks))
# Output might show: CompositeElement, Table, etc.

# Step 4: Extract text and metadata for RAG
rag_documents = []
for chunk in chunks:
    doc = {
        "text": chunk.text,
        "metadata": chunk.metadata.to_dict(),
        "element_id": chunk.id,
        "type": type(chunk).__name__,
    }
    rag_documents.append(doc)

# Step 5: Embed chunks (using OpenAI as example)
from jet.adapters.langchain.embed_llama_cpp import LlamaCppEmbeddings

embeddings = LlamaCppEmbeddings()
texts = [doc["text"] for doc in rag_documents]
metadatas = [doc["metadata"] for doc in rag_documents]

# Create embeddings
embedded_chunks = embeddings.embed_documents(texts)

# Step 6: Store in vector database (example with Chroma)
from langchain_chroma import Chroma
from langchain_core.documents import Document

documents = [
    Document(page_content=doc["text"], metadata=doc["metadata"])
    for doc in rag_documents
]

vector_store = Chroma.from_documents(documents=documents, embedding=embeddings)

# Step 7: Query with RAG
from jet.adapters.langchain.chat_llama_cpp import LlamaCppChatModel
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

llm = LlamaCppChatModel()
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
)

response = qa_chain.invoke({"query": "Explain the data preprocessing steps"})
print(response["result"])
