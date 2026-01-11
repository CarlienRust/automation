from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.embeddings import HuggingFaceEmbeddings
from redis import Redis
import json

embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
cache = Redis(host='n8n-dragonfly-1', port=6379)

def score_answer(query: str, response: str, source: str = None, embed_model=embed_model, threshold=0.5):
    cache_key = f"score:{query}:{response}:{source or 'unknown'}"
    cached = cache.get(cache_key)
    if cached:
        return float(cached)

    q_vec = embed_model.embed_query(query)
    a_vec = embed_model.embed_query(response)
    score = float(cosine_similarity([q_vec], [a_vec])[0][0])

    cache.setex(cache_key, 3600, str(score))

    return score
