"""
Turftopic EDA Server - FastAPI Backend

DEFINITION:
A high-performance REST API for Exploratory Data Analysis (EDA) using
contextual topic modeling. It wraps the 'turftopic' library to provide
a unified interface for discovering latent themes in text and analyzing
new documents against those themes.

KEY FEATURES:
1. Multi-Model Architecture: Supports Topeax (Clustering/TSNE), KeyNMF,
   SensTopic, and GMM (with PCA) via a dynamic factory pattern.
2. Hybrid Inference Engine: Implements a dual-strategy analysis system.
   It uses direct vector transformation for compatible models (GMM/KeyNMF)
   and a cosine-similarity nearest-neighbor fallback for models that lack
   a transform method (Topeax/TSNE), ensuring robustness across all algorithms.
3. Stateful Model Management: Maintains an in-memory store of trained models,
   allowing for persistent topic discovery and repeated analysis without
   retraining.
4. Interactive Visualization Ready: Designed to pair with a frontend dashboard
   (e.g., index.html) for real-time topic exploration and document scoring.

USAGE EXAMPLES:

1. Start the Server:
   $ uvicorn turftopic_api:app --reload --port 8001

2. Discover Topics (Train a Model):
   POST /api/topics/discover
   Body: {
       "use_sample_data": true,
       "model_type": "topeax_auto",
       "random_state": 42
   }
   -> Returns a unique model_id, discovered topics, and processing time.

3. List Active Models:
   GET /api/models
   -> Returns metadata for all currently loaded models in memory.

4. Inspect Specific Topics:
   GET /api/models/{model_id}/topics
   -> Returns detailed keyword lists and representative documents for each topic.

5. Analyze New Documents (Inference):
   POST /api/models/{model_id}/analyze
   Body: {
       "documents": [
           "Tesla stock jumped after new autonomous driving features.",
           "Central banks are adjusting interest rates to combat inflation."
       ]
   }
   -> Returns topic distribution scores and dominant topic labels for each input.

6. Cleanup Resources:
   DELETE /api/models/{model_id}
   -> Removes a specific model from memory to free up resources.

7. Interactive Dashboard:
   Open the provided 'index.html' in a browser to visualize topics via
   Apache ECharts and perform real-time analysis without writing code.
"""

import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import GMM, KeyNMF, SensTopic, Topeax

APP_TITLE = "Turftopic EDA Server"
APP_VERSION = "0.1.0"
MODEL_STORE: Dict[str, Dict[str, Any]] = {}

encoder = LlamaCppEncoder()
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# Define PCA reducer for GMM
pca_reducer = PCA(n_components=10, random_state=42)


class TopicDiscoveryRequest(BaseModel):
    documents: Optional[List[str]] = None
    model_type: str = "topeax_auto"
    n_components: Optional[int] = None
    vectorizer_type: str = "word"
    random_state: int = 42
    use_sample_data: bool = False


class DocumentAnalysisRequest(BaseModel):
    documents: List[str]


class ModelInfo(BaseModel):
    model_id: str
    model_type: str
    n_topics: int
    n_documents: int
    created_at: str
    status: str


class TopicResponse(BaseModel):
    topic_id: int
    name: str
    top_words: List[str]
    document_count: int
    representative_docs: List[Dict[str, Any]]


class DiscoveryResponse(BaseModel):
    model_id: str
    n_topics_discovered: int
    topics: List[TopicResponse]
    processing_time_ms: float


class AnalysisResponse(BaseModel):
    document: str
    topic_distribution: List[Dict[str, Any]]
    dominant_topic_id: int
    dominant_topic_name: str


def load_sample_data() -> List[str]:
    """Load sample documents."""
    return CORPUS_LG


def create_model(model_type: str, n_components: Optional[int], random_state: int):
    """Factory function to create Turftopic models."""
    if model_type == "topeax_auto":
        # Topeax uses TSNE internally which doesn't support .transform()
        # We'll handle this specially in the analyze endpoint
        return Topeax(
            encoder=encoder,
            vectorizer=vectorizer,
            random_state=random_state,
        )
    elif model_type == "keynmf_auto":
        return KeyNMF(
            n_components="auto",
            encoder=encoder,
            vectorizer=vectorizer,
            random_state=random_state,
        )
    elif model_type == "sens_topic_auto":
        return SensTopic(
            n_components="auto",
            encoder=encoder,
            vectorizer=vectorizer,
            random_state=random_state,
        )
    elif model_type == "keynmf":
        if n_components is None:
            raise ValueError("n_components required")
        return KeyNMF(
            n_components=n_components,
            encoder=encoder,
            vectorizer=vectorizer,
            random_state=random_state,
        )
    elif model_type == "gmm":
        if n_components is None:
            raise ValueError("n_components required")
        # GMM accepts dimensionality_reduction. We use PCA here.
        return GMM(
            n_components=n_components,
            encoder=encoder,
            vectorizer=vectorizer,
            dimensionality_reduction=pca_reducer,
            random_state=random_state,
        )
    elif model_type == "sens_topic":
        if n_components is None:
            raise ValueError("n_components required")
        return SensTopic(
            n_components=n_components,
            encoder=encoder,
            vectorizer=vectorizer,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def get_topic_words(model, topic_id: int, top_k: int = 5) -> List[str]:
    """Safely extract top words for a topic."""
    try:
        # get_top_words returns list[list[str]] for ALL topics
        all_words = model.get_top_words(top_k=top_k)
        if all_words and len(all_words) > topic_id:
            return all_words[topic_id]
        return []
    except Exception as e:
        print(f"Error getting words for topic {topic_id}: {e}")
        return []


def generate_topic_name(model, topic_id: int, top_k: int = 5) -> str:
    """Generate a human-readable topic name using keywords."""
    words = get_topic_words(model, topic_id, top_k)
    if not words:
        return f"Topic_{topic_id}"
    valid_words = [w for w in words if w]
    if not valid_words:
        return f"Topic_{topic_id}"
    return "_".join(valid_words[:3])


def model_supports_transform(model) -> bool:
    """Check if a model supports the transform method for new documents."""
    # Models that use TSNE internally don't support transform
    # Topeax uses TSNE by default
    if isinstance(model, Topeax):
        return False

    # Check if the dimensionality reduction method has transform
    if (
        hasattr(model, "dimensionality_reduction")
        and model.dimensionality_reduction is not None
    ):
        return hasattr(model.dimensionality_reduction, "transform")

    # KeyNMF and SensTopic don't use dimensionality reduction in the same way
    # They should support transform through their own implementation
    return True


def analyze_document_with_model(
    model, doc: str, documents: List[str], doc_topic_matrix
) -> AnalysisResponse:
    """Analyze a single document using the appropriate method for the model type."""

    # Method 1: Try using transform() if supported
    if model_supports_transform(model):
        try:
            doc_embedding = model.transform([doc])
            if doc_embedding.ndim == 1:
                doc_embedding = doc_embedding.reshape(1, -1)
            topic_scores = doc_embedding[0]

            # Get top 3 topics
            top_indices = np.argsort(topic_scores)[::-1][:3]

            distribution = [
                {
                    "topic_id": int(idx),
                    "topic_name": generate_topic_name(model, idx),
                    "score": float(topic_scores[idx]),
                }
                for idx in top_indices
                if topic_scores[idx] > 0.01
            ]

            dominant_idx = int(np.argmax(topic_scores))

            return AnalysisResponse(
                document=doc[:100],
                topic_distribution=distribution,
                dominant_topic_id=dominant_idx,
                dominant_topic_name=generate_topic_name(model, dominant_idx),
            )
        except Exception as e:
            print(f"Transform method failed: {e}")

    # Method 2: For models without transform (like Topeax with TSNE),
    # use nearest neighbor approach based on existing embeddings
    try:
        # Encode the new document
        doc_embedding = model.encode_documents([doc])

        # Calculate cosine similarity with all training documents
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = cosine_similarity(doc_embedding, model.embeddings)[0]

        # Find most similar documents
        top_similar_indices = np.argsort(similarities)[::-1][:10]

        # Use weighted average of topic distributions from similar documents
        topic_scores = np.zeros(model.components_.shape[0])
        total_weight = 0

        for idx in top_similar_indices:
            weight = similarities[idx]
            if weight > 0.1:  # Only consider sufficiently similar documents
                topic_scores += weight * doc_topic_matrix[idx]
                total_weight += weight

        if total_weight > 0:
            topic_scores /= total_weight

        # Get top 3 topics
        top_indices = np.argsort(topic_scores)[::-1][:3]

        distribution = [
            {
                "topic_id": int(idx),
                "topic_name": generate_topic_name(model, idx),
                "score": float(topic_scores[idx]),
            }
            for idx in top_indices
            if topic_scores[idx] > 0.01
        ]

        dominant_idx = int(np.argmax(topic_scores))

        return AnalysisResponse(
            document=doc[:100],
            topic_distribution=distribution,
            dominant_topic_id=dominant_idx,
            dominant_topic_name=generate_topic_name(model, dominant_idx),
        )

    except Exception as e:
        print(f"Fallback analysis failed: {e}")
        raise


app = FastAPI(title=APP_TITLE, version=APP_VERSION)


@app.get("/")
def read_root():
    return {"message": "Welcome to Turftopic EDA Server", "docs": "/docs"}


@app.post("/api/topics/discover", response_model=DiscoveryResponse)
def discover_topics(request: TopicDiscoveryRequest):
    start_time = time.time()

    if request.use_sample_data:
        documents = load_sample_data()
    elif request.documents:
        documents = request.documents
    else:
        raise HTTPException(
            status_code=400, detail="Provide documents or set use_sample_data=true"
        )

    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided")

    try:
        model = create_model(
            request.model_type, request.n_components, request.random_state
        )

        # Fit model
        doc_topic_matrix = model.fit_transform(documents)

        # Ensure matrix is 2D
        if doc_topic_matrix.ndim == 1:
            doc_topic_matrix = doc_topic_matrix.reshape(1, -1)

        n_topics = model.components_.shape[0]
        topics = []

        for topic_id in range(n_topics):
            try:
                top_words = get_topic_words(model, topic_id, top_k=10)

                # Get representative docs
                topic_scores = doc_topic_matrix[:, topic_id]
                rep_docs_indices = np.argsort(topic_scores)[::-1][:3]

                rep_docs = [
                    {
                        "doc_index": int(idx),
                        "score": float(topic_scores[idx]),
                        "text": documents[idx][:100],
                    }
                    for idx in rep_docs_indices
                ]

                doc_count = int(np.sum(topic_scores > 0.1))
                topic_name = generate_topic_name(model, topic_id)

                topics.append(
                    TopicResponse(
                        topic_id=topic_id,
                        name=topic_name,
                        top_words=top_words,
                        document_count=doc_count,
                        representative_docs=rep_docs,
                    )
                )
            except Exception as e:
                print(f"Error processing topic {topic_id}: {e}")
                continue

        model_id = str(uuid.uuid4())
        MODEL_STORE[model_id] = {
            "model": model,
            "documents": documents,
            "doc_topic_matrix": doc_topic_matrix,
            "created_at": datetime.now().isoformat(),
            "model_type": request.model_type,
        }

        processing_time = (time.time() - start_time) * 1000

        return DiscoveryResponse(
            model_id=model_id,
            n_topics_discovered=n_topics,
            topics=topics,
            processing_time_ms=processing_time,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model training failed: {str(e)}")


@app.get("/api/models", response_model=List[ModelInfo])
def list_models():
    models = []
    for model_id, data in MODEL_STORE.items():
        models.append(
            ModelInfo(
                model_id=model_id,
                model_type=data["model_type"],
                n_topics=data["model"].components_.shape[0],
                n_documents=len(data["documents"]),
                created_at=data["created_at"],
                status="ready",
            )
        )
    return models


@app.get("/api/models/{model_id}/topics", response_model=List[TopicResponse])
def get_model_topics(model_id: str):
    if model_id not in MODEL_STORE:
        raise HTTPException(status_code=404, detail="Model not found")

    model_data = MODEL_STORE[model_id]
    model = model_data["model"]
    documents = model_data["documents"]
    doc_topic_matrix = model_data["doc_topic_matrix"]

    n_topics = model.components_.shape[0]
    topics = []

    for topic_id in range(n_topics):
        try:
            top_words = get_topic_words(model, topic_id, top_k=10)
            topic_scores = doc_topic_matrix[:, topic_id]
            rep_docs_indices = np.argsort(topic_scores)[::-1][:3]

            rep_docs = [
                {
                    "doc_index": int(idx),
                    "score": float(topic_scores[idx]),
                    "text": documents[idx][:100],
                }
                for idx in rep_docs_indices
            ]

            doc_count = int(np.sum(topic_scores > 0.1))
            topic_name = generate_topic_name(model, topic_id)

            topics.append(
                TopicResponse(
                    topic_id=topic_id,
                    name=topic_name,
                    top_words=top_words,
                    document_count=doc_count,
                    representative_docs=rep_docs,
                )
            )
        except Exception as e:
            print(f"Error retrieving topic {topic_id}: {e}")
            continue

    return topics


@app.post("/api/models/{model_id}/analyze", response_model=List[AnalysisResponse])
def analyze_documents(model_id: str, request: DocumentAnalysisRequest):
    if model_id not in MODEL_STORE:
        raise HTTPException(status_code=404, detail="Model not found")

    model_data = MODEL_STORE[model_id]
    model = model_data["model"]
    documents = model_data["documents"]
    doc_topic_matrix = model_data["doc_topic_matrix"]

    results = []
    for doc in request.documents:
        try:
            result = analyze_document_with_model(
                model, doc, documents, doc_topic_matrix
            )
            results.append(result)
        except Exception as e:
            print(f"Error analyzing document: {e}")
            results.append(
                AnalysisResponse(
                    document=doc[:100],
                    topic_distribution=[],
                    dominant_topic_id=-1,
                    dominant_topic_name="Error",
                )
            )

    return results


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    if model_id not in MODEL_STORE:
        raise HTTPException(status_code=404, detail="Model not found")

    del MODEL_STORE[model_id]
    return {"success": True, "message": f"Model {model_id} deleted"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
