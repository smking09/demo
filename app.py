import ollama
import time
import csv
import os

from datetime import datetime

from text_embedding import (
    build_index,
    retrieve_documents
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL = "qwen2.5:1.5b"
TEMPERATURE = 0.8

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "evaluation_results.csv"
)


# ==========================================
# 2. BUILD EMBEDDING INDEX
# ==========================================

print("\nBuilding RAG embedding index...")

index_start = time.perf_counter()

index, chunks = build_index()

index_build_time = (
    time.perf_counter() - index_start
)

print("\nIndex built successfully.")

print("Total chunks:", len(chunks))

print("Embedding dimensions:", index.d)

print(
    f"Index build time: {index_build_time:.4f}s"
)


# ==========================================
# 3. ASK ASSISTANT
# ==========================================

def ask_assistant(question):

    request_start = time.perf_counter()

    # --------------------------------------
    # STAGE 1: DOCUMENT RETRIEVAL
    # --------------------------------------

    retrieved, retrieval_time = retrieve_documents(

        question,

        index,

        chunks,

        top_k=5

    )

    # --------------------------------------
    # STAGE 2: PREPARE CONTEXT
    # --------------------------------------

    prompt_start = time.perf_counter()

    context = "\n\n".join(

        item["text"] for item in retrieved

    )

    if not context:

        context = "No relevant information was retrieved."

    prompt = f"""
You are a startup knowledge assistant.

Answer using only the provided context.
If the answer is not available in the context,
say that you do not have enough information and tell what information you have in your knowledge base.

CONTEXT:

{context}

QUESTION:

{question}
"""

    prompt_preparation_time = (
        time.perf_counter() - prompt_start
    )

    # --------------------------------------
    # STAGE 3: OLLAMA MODEL
    # --------------------------------------

    model_start = time.perf_counter()

    response = ollama.chat(

        model=MODEL,

        messages=[

            {
                "role": "user",
                "content": prompt
            }

        ],

        options={

            "temperature": TEMPERATURE,

            "num_predict": 200

        }

    )

    model_wall_time = (
        time.perf_counter() - model_start
    )

    answer = response["message"]["content"]

    # --------------------------------------
    # STAGE 4: MODEL TIMING
    # --------------------------------------

    load_time = (
        response["load_duration"] / 1e9
    )

    prompt_eval_time = (
        response["prompt_eval_duration"] / 1e9
    )

    generation_time = (
        response["eval_duration"] / 1e9
    )

    ollama_total_time = (
        response["total_duration"] / 1e9
    )

    output_tokens = response["eval_count"]

    tokens_per_second = (

        output_tokens / generation_time

        if generation_time > 0 else 0

    )

    end_to_end_time = (
        time.perf_counter() - request_start
    )

    # --------------------------------------
    # STAGE 5: DISPLAY RESULTS
    # --------------------------------------

    print("\n" + "=" * 55)

    print("AI STARTUP KNOWLEDGE ASSISTANT")

    print("=" * 55)

    print("\nQUESTION:")

    print(question)

    print("\nRETRIEVED DOCUMENTS:")

    for item in retrieved:

        print("\nSource:", item["source"])

        print("Page:", item["page"])

        print(
            "Similarity:",
            round(item["score"], 4)
        )

        print("Text:", item["text"])

    print("\nANSWER:")

    print(answer)

    # --------------------------------------
    # STAGE 6: PERFORMANCE EVALUATION
    # --------------------------------------

    print("\nTIMING BREAKDOWN")

    print("-" * 55)

    print(
        f"Index build time (startup): {index_build_time:.4f}s"
    )

    print(
        f"Retrieval time:             {retrieval_time:.4f}s"
    )

    print(
        f"Prompt preparation:         {prompt_preparation_time:.4f}s"
    )

    print(
        f"Model loading:              {load_time:.4f}s"
    )

    print(
        f"Prompt evaluation:          {prompt_eval_time:.4f}s"
    )

    print(
        f"Answer generation:          {generation_time:.4f}s"
    )

    print(
        f"Ollama total time:           {ollama_total_time:.4f}s"
    )

    print(
        f"Model request wall time:    {model_wall_time:.4f}s"
    )

    print(
        f"End-to-end request time:    {end_to_end_time:.4f}s"
    )

    print(
        f"Generated tokens:           {output_tokens}"
    )

    print(
        f"Generation speed:           {tokens_per_second:.2f} tokens/s"
    )

    # --------------------------------------
    # STAGE 7: SAVE EVALUATION RESULTS
    # --------------------------------------

    file_exists = os.path.exists(CSV_PATH)

    with open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if not file_exists or os.path.getsize(CSV_PATH) == 0:

            writer.writerow([

                "timestamp",

                "model",

                "question",

                "retrieval_time",

                "prompt_preparation_time",

                "model_loading_time",

                "prompt_evaluation_time",

                "generation_time",

                "ollama_total_time",

                "model_wall_time",

                "end_to_end_time",

                "output_tokens",

                "tokens_per_second",

                "answer"

            ])

        writer.writerow([

            datetime.now().isoformat(
                timespec="seconds"
            ),

            MODEL,

            question,

            retrieval_time,

            prompt_preparation_time,

            load_time,

            prompt_eval_time,

            generation_time,

            ollama_total_time,

            model_wall_time,

            end_to_end_time,

            output_tokens,

            tokens_per_second,

            answer.replace("\n", " ")

        ])


# ==========================================
# 4. MAIN APPLICATION LOOP
# ==========================================

if __name__ == "__main__":

    print("\n" + "=" * 55)

    print("STARTUP ASSISTANT READY")

    print("=" * 55)

    print("LLM:", MODEL)

    print("Embedding model: all-MiniLM-L6-v2")

    print("Vector database: FAISS")

    while True:

        question = input(
            "\nAsk a startup question (or type exit): "
        )

        if question.lower().strip() == "exit":

            print("Assistant stopped.")

            break

        if not question.strip():

            print("Please enter a question.")

            continue

        try:

            ask_assistant(question)

        except Exception as error:

            print("\nError while processing question:")

            print(error)
