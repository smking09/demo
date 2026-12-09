import requests
import numpy as np
import pandas as pd
import time

from sentence_transformers import SentenceTransformer
documents = [
    "A company in Nepal must follow the applicable company registration procedures.",

    "The Office of Company Registrar
    handles company registration in Nepal.",

    "Companies must comply with applicable
    tax and regulatory requirements.",

    "A private company must maintain its
    required company records.",

    "Businesses should maintain proper
    financial and accounting records."
]
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

document_embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
)
def retrieve_documents(question, top_k=3):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    indices = np.argsort(similarities)[::-1][:top_k]

    results = [documents[i] for i in indices]

    return results
def generate_answer(model, question):

    context = retrieve_documents(question)

    prompt = f"""
    Answer the question using the context.

    Context:
    {context}

    Question:
    {question}

    If the answer is not available
    in the context, say so.
    """

    start = time.perf_counter()

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    end = time.perf_counter()

    return {
        "answer": result["response"],
        "time": end - start
    }
models = [
    "qwen2.5:0.5b",
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "qwen2.5:7b"
]

question = "What organization handles company registration in Nepal?"

results = []

for model in models:

    output = generate_answer(model, question)

    print("\nMODEL:", model)
    print("ANSWER:", output["answer"])
    print("TIME:", output["time"])

    results.append({
        "Model": model,
        "Response": output["answer"],
        "Response Time": output["time"]
    })

df = pd.DataFrame(results)

df.to_csv("rag_results.csv", index=False)
average_quality = (
    accuracy +
    relevance +
    completeness +
    groundedness
) / 4
start = time.perf_counter()

# Generate model response

end = time.perf_counter()

total_time = end - start
tokens = result["eval_count"]

duration = result["eval_duration"] / 1_000_000_000

tokens_per_second = tokens / duration
