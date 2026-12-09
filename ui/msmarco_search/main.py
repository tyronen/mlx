# type: ignore[assignment,attr-defined,index]
import logging
import os
import random
from typing import Any

import numpy as np
import redis
import torch

from common import utils
from models import msmarco_search
from models.msmarco_tokenizer import Word2VecTokenizer

# VectorSet key written by training/msmarco_search/store_documents.py.
VECTOR_KEY = "doc_vectors"

# Write the model version here or find some way to derive it from the model
# eg. from the model files name
model_version = "0.1.0"


utils.setup_logging()
device = utils.get_device()
tokenizer = Word2VecTokenizer()
checkpoint = torch.load(msmarco_search.MODEL_FILE, map_location=device)

query_tower = msmarco_search.QueryTower(
    tokenizer.embeddings,
    embed_dim=checkpoint["embed_dim"],
    dropout_rate=checkpoint["dropout_rate"],
).to(device)
query_tower.load_state_dict(checkpoint["query_tower"])
redis_host = os.getenv("REDIS_HOST", "localhost")
redis_port = int(os.getenv("REDIS_PORT", "6379"))
redis_client: redis.Redis = redis.Redis(host=redis_host, port=redis_port, db=0)


# Define the endpoints
def ping():
    return "ok"


def version():
    return {"version": model_version}


def search(query):
    global query_tower, redis_client, tokenizer, device
    if (query_tower is None) or (tokenizer is None) or (redis_client is None):
        raise Exception("App not initialized.")

    start_time = os.times().elapsed

    # Get search results
    documents = do_search(query, query_tower, redis_client, tokenizer, device)

    # Get ground truth
    ground_truth_docs = get_ground_truth_docs(query)
    ground_truth_similarities = calculate_ground_truth_similarity(
        query, ground_truth_docs
    )

    end_time = os.times().elapsed
    latency = (end_time - start_time) * 1000

    # Check if top result matches ground truth
    has_match = False
    if documents and ground_truth_docs:
        top_doc_id = documents[0][0]
        gt_doc_ids = [gt["doc_id"] for gt in ground_truth_docs]
        has_match = any(gt_id in top_doc_id for gt_id in gt_doc_ids)

        logging.info(f"Query: {query}")
        logging.info(f"Top result: {documents[0]}")
        logging.info(f"Ground truth: {ground_truth_docs[0]}")

    response = {
        "documents": documents,
        "ground_truth": ground_truth_similarities,
        "query": query,
        "latency": int(latency),
        "version": model_version,
        "evaluation": {
            "has_ground_truth": len(ground_truth_docs) > 0,
            "top_result_matches_gt": has_match,
            "num_ground_truth_docs": len(ground_truth_docs),
        },
    }

    {
        "Latency": int(latency),
        "Version": model_version,
        "Input": query,
        "Document": documents[0][:50] if documents else None,
        "HasGroundTruth": len(ground_truth_docs) > 0,
        "MatchesGroundTruth": has_match,
    }

    return response


def do_search(query, query_tower, redis_client, tokenizer, device, top_k=5):
    query_tower.eval()
    with torch.no_grad():
        tokenized_query = tokenizer(query)["input_ids"].to(device)

        query_embedding = (
            query_tower(tokenized_query).cpu().numpy().astype(np.float32).flatten()
        )
        query_embedding = np.ascontiguousarray(query_embedding)

    # Redis 8 VectorSet KNN. WITHSCORES returns cosine similarity rescaled to
    # (1+cos)/2, so map back to the cosine scale the UI thresholds expect.
    res = redis_client.execute_command(
        "VSIM", VECTOR_KEY, "FP32", query_embedding.tobytes(), "COUNT", top_k, "WITHSCORES"
    )
    pairs = list(zip(res[::2], res[1::2]))
    if not pairs:
        return []

    # Element names are the doc:{id} hash keys — join straight to their text.
    pipe = redis_client.pipeline()
    for doc_id, _ in pairs:
        pipe.hget(doc_id, "text")
    texts = pipe.execute()

    search_results = []
    for (doc_id, score), text in zip(pairs, texts):
        doc_id = doc_id.decode("utf-8") if isinstance(doc_id, bytes) else doc_id
        similarity = 2.0 * float(score) - 1.0
        text = text.decode("utf-8") if isinstance(text, bytes) else text
        search_results.append((doc_id, similarity, text))

    return search_results


def get_ground_truth_docs(query: str) -> list[dict[str, Any]]:
    """Get ground truth positive documents for a query"""
    global redis_client
    try:
        positive_doc_ids = redis_client.smembers(f"query_positive:{query}")
        positive_docs: list[dict[str, Any]] = []

        for doc_id in positive_doc_ids:
            doc_id_str = (
                "doc:" + doc_id.decode("utf-8") if isinstance(doc_id, bytes) else doc_id
            )
            doc_data = redis_client.hmget(f"{doc_id_str}", ["text"])
            if doc_data and doc_data[0]:
                text = (
                    doc_data[0].decode("utf-8")
                    if isinstance(
                        doc_data[0], bytes
                    )  # pyright: ignore[reportIndexIssue]
                    else doc_data[0]
                )
                positive_docs.append(
                    {
                        "doc_id": doc_id_str,
                        "text": text,
                        "similarity": 1.0,  # Ground truth
                    }
                )

        return positive_docs
    except Exception as e:
        logging.error(f"Error getting ground truth for query '{query}': {e}")
        return []


def calculate_ground_truth_similarity(
    query: str, ground_truth_docs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    global query_tower, tokenizer, device
    """Calculate actual similarity between query and ground truth docs"""
    if not ground_truth_docs:
        return []

    query_tower.eval()
    with torch.no_grad():
        # Get query embedding
        tokenized_query = tokenizer(query)["input_ids"].to(device)
        query_embedding = query_tower(tokenized_query).cpu().numpy().flatten()

        # Calculate similarities to ground truth docs
        results: list[dict[str, Any]] = []
        for gt_doc in ground_truth_docs:
            doc_id = gt_doc["doc_id"]
            # Get document embedding from Redis
            doc_embedding_bytes = redis_client.hget(f"{doc_id}", "embedding")
            if doc_embedding_bytes:
                # Ensure we have bytes data
                if isinstance(doc_embedding_bytes, str):
                    doc_embedding_bytes = doc_embedding_bytes.encode("utf-8")
                doc_embedding = np.frombuffer(doc_embedding_bytes, dtype=np.float32)  # type: ignore[arg-type]
                similarity = np.dot(query_embedding, doc_embedding)
                results.append(
                    {
                        "doc_id": doc_id,
                        "text": gt_doc["text"],
                        "similarity": float(similarity),
                    }
                )

        return results


def get_random_query() -> dict[str, Any]:
    """Get a random query that has ground truth data"""
    all_queries = redis_client.smembers("all_queries")
    if not all_queries:
        return {"error": "No queries found in database"}

    # Convert bytes to strings and pick random
    query_list = [q.decode("utf-8") if isinstance(q, bytes) else q for q in all_queries]
    random_query = random.choice(query_list)

    return search(random_query)
