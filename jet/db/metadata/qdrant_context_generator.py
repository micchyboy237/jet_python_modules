import json

from jet.transformers.object import make_serializable
from qdrant_client import QdrantClient

client = QdrantClient(url="http://192.168.68.150:6333")

# Get collection info
collection_info = client.get_collection(collection_name="jav_videos")
print("collection_info:")
print(json.dumps(make_serializable(collection_info), indent=1, ensure_ascii=False))
