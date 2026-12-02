# jet/adapters/turftopic/examples/advanced/missav/shared_resources.py
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav.data import get_corpus
from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer
from rich.console import Console

console = Console()


class SharedResources:
    def __init__(self, code: str):
        self.code = code
        self._corpus = None
        self._embeddings = None
        self._vectorizer = None
        self._encoder = None

    @property
    def encoder(self) -> LlamaCppEncoder:
        if self._encoder is None:
            console.print("[bold cyan]Initializing Encoder...[/bold cyan]")
            self._encoder = LlamaCppEncoder()
        return self._encoder

    def load_data(self):
        """Loads corpus, generates embeddings, and fits vectorizer once."""
        if self._corpus is not None:
            return

        console.print(f"[bold cyan]Loading Corpus for code: {self.code}...[/bold cyan]")
        self._corpus = get_corpus(self.code)
        console.print(f"Corpus size: {len(self._corpus)} documents")

        console.print("[bold cyan]Generating Embeddings (One-time cost)...[/bold cyan]")
        # This is the expensive step we want to do only once
        self._embeddings = self.encoder.encode(self._corpus)
        console.print(f"Embeddings shape: {self._embeddings.shape}")

        console.print("[bold cyan]Fitting Vectorizer...[/bold cyan]")
        self._vectorizer = EntityFreeVectorizer()
        # Fit vectorizer to get vocabulary consistent across models
        self._vectorizer.fit(self._corpus)
        console.print("Vectorizer fitted.")

    @property
    def corpus(self):
        self.load_data()
        return self._corpus

    @property
    def embeddings(self):
        self.load_data()
        return self._embeddings

    @property
    def vectorizer(self):
        self.load_data()
        return self._vectorizer
