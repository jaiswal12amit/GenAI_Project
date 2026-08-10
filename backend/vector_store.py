from pathlib import Path
import pickle
import gc

from langchain_chroma import Chroma

from config import CHROMA_DB_DIR
from backend.embedding import get_embedding_model

CHUNKS_FILE = Path(CHROMA_DB_DIR) / "chunks.pkl"


def create_vector_store(chunks):
    """
    Create Chroma vector database and save chunks for BM25 retrieval.
    """

    from collections import Counter

    Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)

    embeddings = get_embedding_model()

    # Delete old database first
    if vector_store_exists():
        delete_vector_store()

    # -----------------------------
    # Debug
    # -----------------------------
    print("\n" + "=" * 100)
    print("CREATING KNOWLEDGE BASE")
    print("Total Chunks:", len(chunks))

    counter = Counter()

    for chunk in chunks:
        counter[chunk.metadata.get("source", "Unknown")] += 1

    print("\nChunks Per Source")

    for source, count in counter.items():
        print(f"{source} -> {count}")

    print("=" * 100)

    # -----------------------------
    # Create Chroma
    # -----------------------------
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DB_DIR),
    )

    # Save chunks for BM25
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)

    # -----------------------------
    # Verify Chroma
    # -----------------------------
    data = vector_store.get()

    counter = Counter()

    for meta in data["metadatas"]:
        counter[meta.get("source", "Unknown")] += 1

    print("\nDOCUMENTS STORED IN CHROMA")

    for source, count in counter.items():
        print(f"{source} -> {count}")

    print("=" * 100)

    return vector_store


def load_vector_store():

    embeddings = get_embedding_model()

    return Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embeddings,
    )


def load_chunks():

    if CHUNKS_FILE.exists():
        with open(CHUNKS_FILE, "rb") as f:
            return pickle.load(f)

    return []


def vector_store_exists():

    return CHUNKS_FILE.exists()


def delete_vector_store():
    """
    Completely delete the vector database.
    """

    import shutil
    import time

    gc.collect()

    db_path = Path(CHROMA_DB_DIR)

    # Delete BM25 chunks
    if CHUNKS_FILE.exists():
        CHUNKS_FILE.unlink()

    # Try deleting the Chroma folder several times
    if db_path.exists():

        for _ in range(5):

            try:
                shutil.rmtree(db_path)

                if not db_path.exists():
                    break

            except PermissionError:
                gc.collect()
                time.sleep(1)

            except Exception:
                break

    db_path.mkdir(parents=True, exist_ok=True)

    gc.collect()