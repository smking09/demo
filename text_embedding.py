
import os
import time
import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "all-MiniLM-L6-v2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PDF_PATH = os.path.join(
    BASE_DIR,
    "Williams Obstetrics 24th Edition.pdf"
)

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading Sentence Transformer model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")


# ==========================================
# 3. SYNTHETIC DATA
# ==========================================

SYNTHETIC_DOCUMENTS = [

    "A startup business plan describes the business idea, target customers, market opportunity, revenue model, costs, and growth strategy.",

    "A company registration process may involve choosing a company name, preparing incorporation documents, identifying founders or shareholders, and submitting an application to the relevant authority.",

    "Founders should maintain important company records, including incorporation documents, ownership information, meeting records, financial records, and relevant agreements.",

    "A startup budget estimates expected expenses such as salaries, office costs, software, marketing, product development, and operational expenses.",

    "A minimum viable product or MVP is a basic version of a product that allows a startup to test its main idea with early users and collect feedback.",

    "Customer research helps founders understand customer problems, needs, preferences, and willingness to pay before investing heavily in a product."

]


# ==========================================
# 4. EXTRACT PDF TEXT
# ==========================================

def extract_pdf_text(pdf_path):

    documents = []

    if not os.path.exists(pdf_path):

        print("PDF not found:", pdf_path)

        return documents

    pdf = fitz.open(pdf_path)

    for page_number, page in enumerate(pdf):

        text = page.get_text().strip()

        if text:

            documents.append({

                "text": text,

                "source": os.path.basename(pdf_path),

                "page": page_number + 1

            })

    pdf.close()

    print("PDF pages extracted:", len(documents))

    return documents


# ==========================================
# 5. LOAD DOCUMENTS
# ==========================================

def load_documents():

    documents = []

    # Load PDF
    pdf_documents = extract_pdf_text(PDF_PATH)

    documents.extend(pdf_documents)

    # Load synthetic data
    for text in SYNTHETIC_DOCUMENTS:

        documents.append({

            "text": text,

            "source": "synthetic_data",

            "page": None

        })

    print("Total documents loaded:", len(documents))

    return documents


# ==========================================
# 6. TEXT CHUNKING
# ==========================================

def chunk_text(documents):

    chunks = []

    for document in documents:

        words = document["text"].split()

        step = CHUNK_SIZE - CHUNK_OVERLAP

        for start in range(0, len(words), step):

            chunk = " ".join(
                words[start:start + CHUNK_SIZE]
            )

            if chunk.strip():

                chunks.append({

                    "text": chunk,

                    "source": document["source"],

                    "page": document["page"]

                })

    print("Total chunks generated:", len(chunks))

    return chunks


# ==========================================
# 7. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):

    if not chunks:

        raise ValueError(
            "No text chunks available for embedding."
        )

    texts = [
        chunk["text"] for chunk in chunks
    ]

    start_time = time.perf_counter()

    embeddings = model.encode(

        texts,

        batch_size=32,

        show_progress_bar=True,

        convert_to_numpy=True,

        normalize_embeddings=True

    )

    embedding_time = (
        time.perf_counter() - start_time
    )

    embeddings = embeddings.astype("float32")

    print("Embedding shape:", embeddings.shape)

    print(
        f"Embedding generation time: {embedding_time:.4f}s"
    )

    return embeddings


# ==========================================
# 8. CREATE FAISS INDEX
# ==========================================

def create_vector_database(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("FAISS index created successfully!")

    return index


# ==========================================
# 9. BUILD COMPLETE INDEX
# ==========================================

def build_index():

    documents = load_documents()

    chunks = chunk_text(documents)

    embeddings = generate_embeddings(chunks)

    index = create_vector_database(embeddings)

    return index, chunks


# ==========================================
# 10. SEMANTIC SEARCH
# ==========================================

def retrieve_documents(
    question,
    index,
    chunks,
    top_k=3
):

    start_time = time.perf_counter()

    query_embedding = model.encode(

        [question],

        convert_to_numpy=True,

        normalize_embeddings=True

    ).astype("float32")

    scores, indices = index.search(

        query_embedding,

        min(top_k, len(chunks))

    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({

            "text": chunks[idx]["text"],

            "source": chunks[idx]["source"],

            "page": chunks[idx]["page"],

            "score": float(score)

        })

    retrieval_time = (
        time.perf_counter() - start_time
    )

    return results, retrieval_time
