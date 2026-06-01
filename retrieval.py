"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable
import numpy as np
import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate.

    Properties:
      - doc_id (text, filterable): globally-unique "{subset}:{post_id}"
      - subset (text, filterable): one of "programmers" / "webmasters" / "android"
      - title (text, BM25-indexed)
      - question_text (text, BM25-indexed)
      - answer_text (text, BM25-indexed)
      - text (text, stored — NOT BM25-indexed; double-counts otherwise)

    Class-level config:
      - vectorizer: "none" (we supply vectors externally)
      - vectorIndexConfig: {"distance": "cosine"}

    If the class already exists, delete it first (so re-running create_schema
    on an existing index is idempotent).

    The BM25 retrieval surface is the three BM25-indexed properties; `text`
    exists as the unified dense-embedding source and a backward-compat
    "full doc" view but does not participate in BM25.
    """
    # if the class exists, delete it
    try:
        if client.schema.exists(CLASS_NAME):
            client.schema.delete_class(CLASS_NAME)
    except Exception:
        pass
    
    # build the class definition dict with the 6 properties above
    # client.schema.create_class(class_def)
    class_def = {
        "class": CLASS_NAME,
        "description": "Stack Exchange technical Q&A posts",
        "vectorizer": "none",  # نمرر المتجهات يدوياً من الخارج
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"  
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"  
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word"  
            }
        ]
    }
    
    client.schema.create_class(class_def) 

def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class.

    For each line in `corpus_path` (JSONL, one document per line):
      - Embed `row["text"]` with `embedder.encode(...)` (returns a numpy array)
      - Add a Weaviate object with vector=qv.tolist() and all 6 properties
        populated from the row.

    Use `client.batch` for efficiency. Call `client.batch.flush()` (or use
    a `with client.batch as batch:` context) so the final batch commits.

    Returns the count of ingested objects (verify via Aggregate query, or
    simply track count as you ingest).
    """
    rows = []
    # load the corpus from corpus_path (JSONL)
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                
    if not rows:
        return 0
    
    # batch-embed the texts (model.encode(texts, batch_size=64) for speed)
    texts = [row["text"] for row in rows]
    vectors = embedder.encode(texts, batch_size=64)

    # ingest each row with vector + all 6 properties
    # flush the batch and return the count
    count = 0
    with client.batch(batch_size=100) as batch:
        for row, vec in zip(rows, vectors):
            properties = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"]
            }
            
            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vec.tolist()
            )
            count += 1
            
    return count

def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval. Return ordered list of doc_id strings, length <= k.

    Use:
        client.query.get("Post", ["doc_id"]).with_bm25(query=query).with_limit(k).do()
    """
    # run the BM25 query; extract doc_id values from response
    result = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )
    
    try:
        posts = result["data"]["Get"][CLASS_NAME]
        return [p["doc_id"] for p in posts if p.get("doc_id")]
    except (KeyError, TypeError):
        return []

def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dense retrieval. Embed the query with the same embedder used at ingest.

    Use:
        client.query.get("Post", ["doc_id"]).with_near_vector({"vector": qv}).with_limit(k).do()
    """
    # embed the query (qv = embedder.encode(query).tolist())
    # run the near_vector query; extract doc_id values
    qv = embedder.encode(query).tolist()
    
    result = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )
    
    try:
        posts = result["data"]["Get"][CLASS_NAME]
        return [p["doc_id"] for p in posts if p.get("doc_id")]
    except (KeyError, TypeError):
        return []

def hybrid_search(client: weaviate.Client, query: str, k: int, embedder, alpha: float = 0.5) -> list[str]:
    """Hybrid retrieval. alpha=0.5 is the canonical mix for the base assignment.

    Use:
        client.query.get("Post", ["doc_id"]).with_hybrid(query=query, vector=qv, alpha=alpha).with_limit(k).do()
    """
    # embed the query, run hybrid, extract doc_id values
    qv = embedder.encode(query).tolist()
    
    result = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_hybrid(query=query, vector=qv, alpha=alpha)
        .with_limit(k)
        .do()
    )
    
    try:
        posts = result["data"]["Get"][CLASS_NAME]
        return [p["doc_id"] for p in posts if p.get("doc_id")]
    except (KeyError, TypeError):
        return []

def evaluate_retriever(eval_path: str, search_fn: Callable, k_values=(5, 10)) -> dict:
    """Evaluate a retriever against the labeled set.

    For each (query, gold_doc_id, query_type) row:
      - Call search_fn(query, k=max(k_values))  # one call per query
      - Compute hit@5 (gold in top-5) and hit@10 (gold in top-10)
      - Compute MRR contribution: 1/rank (1-indexed) if gold in top-10, else 0

    Return:
        {
          "recall@5": <mean hit@5>,
          "recall@10": <mean hit@10>,
          "mrr": <mean MRR>,
          "by_type": {  # REQUIRED — used in the comparison brief
            "factoid": {"recall@5": ..., "recall@10": ..., "mrr": ...},
            "paraphrastic": {"recall@5": ..., "recall@10": ..., "mrr": ...}
          }
        }
    """
    # load eval_path (JSONL); iterate rows
    # for each row, call search_fn(query, k=max(k_values)); compute hit@5/hit@10/MRR
    # aggregate across all rows; also split by query_type into by_type
    eval_pairs = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_pairs.append(json.loads(line))

    max_k = max(k_values)
    
    all_h5, all_h10, all_rr = [], [], []
    by_type_data = {}

    for pair in eval_pairs:
        query = pair["query"]
        gold_id = pair["gold_doc_id"]
        q_type = pair.get("query_type", "factoid") 

        if q_type not in by_type_data:
            by_type_data[q_type] = {"h5": [], "h10": [], "rr": []}

        retrieved_ids = search_fn(query, k=max_k)

        h5 = 1.0 if gold_id in retrieved_ids[:5] else 0.0
        h10 = 1.0 if gold_id in retrieved_ids[:10] else 0.0
        
        rr = 0.0
        if gold_id in retrieved_ids[:10]:
            rank = retrieved_ids[:10].index(gold_id) + 1  
            rr = 1.0 / rank

        all_h5.append(h5)
        all_h10.append(h10)
        all_rr.append(rr)

        by_type_data[q_type]["h5"].append(h5)
        by_type_data[q_type]["h10"].append(h10)
        by_type_data[q_type]["rr"].append(rr)

    output = {
        "recall@5": float(np.mean(all_h5)) if all_h5 else 0.0,
        "recall@10": float(np.mean(all_h10)) if all_h10 else 0.0,
        "mrr": float(np.mean(all_rr)) if all_rr else 0.0,
        "by_type": {}
    }

    for q_type, metrics in by_type_data.items():
        output["by_type"][q_type] = {
            "recall@5": float(np.mean(metrics["h5"])) if metrics["h5"] else 0.0,
            "recall@10": float(np.mean(metrics["h10"])) if metrics["h10"] else 0.0,
            "mrr": float(np.mean(metrics["rr"])) if metrics["rr"] else 0.0
        }

    return output