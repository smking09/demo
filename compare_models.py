
import ollama
import time

models = [
    "qwen2.5:0.5b",
    "qwen2.5:1.5b",
    "qwen2.5:3b"
]

question = "Explain Retrieval Augmented Generation in simple words."

for model in models:

    print("\nTesting:", model)

    start = time.perf_counter()

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "user", "content": question}
        ],
        options={"temperature": 0}
    )

    end = time.perf_counter()

    print("\nANSWER:")
    print(response["message"]["content"])

    print("\nPERFORMANCE:")
    print("Total time:", round(end-start, 2), "seconds")

    total_duration = response["total_duration"] / 1e9
    generation_time = response["eval_duration"] / 1e9
    tokens = response["eval_count"]

    print("Model processing time:", round(total_duration, 2))
    print("Generation time:", round(generation_time, 2))
    print("Generated tokens:", tokens)

    if generation_time > 0:
        print(
            "Tokens per second:",
            round(tokens / generation_time, 2)
        )

