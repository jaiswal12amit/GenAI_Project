from pathlib import Path
import pickle
import gc

from langchain_chroma import Chroma

from config import CHROMA_DB_DIR
from backend.embedding import get_embedding_model

CHUNKS_FILE = Path(CHROMA_DB_DIR) / "chunks.pkl"


def create_vector_store(chunks):
    """
    Create or append to the persisted Chroma vector database while preserving
    the existing knowledge base.
    """

    from collections import Counter

    Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)

    embeddings = get_embedding_model()

    existing_chunks = load_chunks() if vector_store_exists() else []

    # -----------------------------
    # Debug
    # -----------------------------
    print("\n" + "=" * 100)
    print("CREATING KNOWLEDGE BASE")
    print("Existing Chunks:", len(existing_chunks))
    print("New Chunks:", len(chunks))

    counter = Counter()

    for chunk in chunks:
        counter[chunk.metadata.get("source", "Unknown")] += 1

    print("\nNew Chunks Per Source")

    for source, count in counter.items():
        print(f"{source} -> {count}")

    print("=" * 100)

    # -----------------------------
    # Create or append Chroma
    # -----------------------------
    if vector_store_exists():
        vector_store = load_vector_store()
        vector_store.add_documents(chunks)
    else:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(CHROMA_DB_DIR),
        )

    # Save chunks for BM25 (existing + new)
    all_chunks = existing_chunks + chunks
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(all_chunks, f)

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
    """
    Return True only when a real persisted Chroma knowledge base is present.
    """

    db_path = Path(CHROMA_DB_DIR)

    if CHUNKS_FILE.exists():
        return True

    if not db_path.exists():
        return False

    try:
        entries = list(db_path.iterdir())
    except OSError:
        return False

    for entry in entries:
        if entry.name == "chroma.sqlite3":
            return True
        if entry.is_dir() and any(entry.iterdir()):
            return True
        if entry.is_file() and entry.name not in {".DS_Store"}:
            return True

    return False


def _normalize_source_name(value):
    if value is None:
        return ""

    text = str(value).strip()
    if not text:
        return ""

    text = text.replace("\\", "/")
    return Path(text).name.lower() if "/" in text or "\\" in text else text.lower()


def delete_source_from_vector_store(source_name):
    """
    Delete all vector entries associated with one source (PDF or URL)
    without resetting the whole knowledge base.
    """
    if not source_name:
        return 0

    target_name = _normalize_source_name(source_name)
    if not target_name:
        return 0

    vector_store = load_vector_store()
    data = vector_store.get(include=["metadatas", "ids"])

    ids_to_delete = []
    metadatas = data.get("metadatas", [])
    ids = data.get("ids", [])

    for idx, meta in enumerate(metadatas):
        if not meta:
            continue

        candidate = (
            meta.get("source")
            or meta.get("file_name")
            or meta.get("url")
            or ""
        )

        if _normalize_source_name(candidate) == target_name:
            if idx < len(ids):
                ids_to_delete.append(ids[idx])

    if not ids_to_delete:
        return 0

    vector_store.delete(ids_to_delete)

    remaining_chunks = [
        chunk for chunk in load_chunks()
        if _normalize_source_name(
            chunk.metadata.get("source")
            or chunk.metadata.get("file_name")
            or chunk.metadata.get("url")
            or ""
        ) != target_name
    ]

    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(remaining_chunks, f)

    return len(ids_to_delete)


def delete_vector_store():
    """
    Completely delete the vector database and leave it in a clean empty state.
    """

    import shutil
    import time

    gc.collect()

    db_path = Path(CHROMA_DB_DIR)

    try:
        vector_store = load_vector_store()
        if hasattr(vector_store, "delete_collection"):
            vector_store.delete_collection()
    except Exception:
        pass

    try:
        if hasattr(vector_store, "client") and hasattr(vector_store.client, "reset"):
            vector_store.client.reset()
    except Exception:
        pass

    if CHUNKS_FILE.exists():
        try:
            CHUNKS_FILE.unlink()
        except Exception:
            pass

    if db_path.exists():
        for _ in range(5):
            try:
                for child in list(db_path.iterdir()):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                if not any(db_path.iterdir()):
                    break
            except Exception:
                pass

            gc.collect()
            time.sleep(1)

    try:
        shutil.rmtree(db_path, ignore_errors=True)
    except Exception:
        pass

    db_path.mkdir(parents=True, exist_ok=True)
    gc.collect()