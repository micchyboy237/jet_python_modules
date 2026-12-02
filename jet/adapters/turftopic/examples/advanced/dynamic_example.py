# jet_python_modules/jet/adapters/turftopic/examples/advanced/dynamic_example.py
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import LARGE_CORPUS, LARGE_TIMESTAMPS
from turftopic import KeyNMF

# Initialize Local Encoder
encoder = LlamaCppEncoder()

model = KeyNMF(
    n_components=5,
    top_n=5,
    encoder=encoder,  # Pass local encoder
    random_state=42,
)

print("Fitting Dynamic KeyNMF with local embeddings...")
document_topic_matrix = model.fit_transform_dynamic(
    LARGE_CORPUS, timestamps=LARGE_TIMESTAMPS, bins=10
)

print("Plotting topic evolution...")
try:
    model.plot_topics_over_time()
except Exception as e:
    print(f"Could not plot: {e}")

print("\nTopic Evolution Table:")
model.print_topics_over_time()

print(f"\nNumber of time slices: {len(model.temporal_components_)}")
print(f"Shape of temporal importance: {model.temporal_importance_.shape}")

time_slice_idx = 4
topic_idx = 0
vocab = model.get_vocab()
components = model.temporal_components_[time_slice_idx]
top_word_indices = components[topic_idx].argsort()[-5:][::-1]
top_words = [vocab[i] for i in top_word_indices]
print(f"\nTop words for Topic {topic_idx} in Time Slice {time_slice_idx}: {top_words}")
