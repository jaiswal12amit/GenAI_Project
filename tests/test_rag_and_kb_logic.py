import os
from pathlib import Path
from types import SimpleNamespace

os.environ["GOOGLE_API_KEY"] = "test-key"

from backend import vector_store as vs


def test_vector_store_exists_when_db_has_chunks_file(tmp_path, monkeypatch):
    db_dir = tmp_path / "chroma_db"
    db_dir.mkdir()
    chunk_file = db_dir / "chunks.pkl"
    chunk_file.write_bytes(b"fake")

    monkeypatch.setattr(vs, "CHROMA_DB_DIR", str(db_dir))
    monkeypatch.setattr(vs, "CHUNKS_FILE", chunk_file)

    assert vs.vector_store_exists() is True


def test_create_vector_store_appends_to_existing_kb(monkeypatch, tmp_path):
    import pickle

    class DummyVectorStore:
        def __init__(self):
            self.added = []

        def add_documents(self, documents):
            self.added.extend(documents)

        def get(self):
            return {"metadatas": [{"source": "existing.pdf"}, {"source": "new.pdf"}]}

    class DummyChroma:
        @staticmethod
        def from_documents(documents, embedding, persist_directory):
            return DummyVectorStore()

    existing_doc = SimpleNamespace(
        page_content="old doc",
        metadata={"source": "existing.pdf"},
    )
    new_doc = SimpleNamespace(
        page_content="new doc",
        metadata={"source": "new.pdf"},
    )

    stored_vector_store = DummyVectorStore()

    monkeypatch.setattr(vs, "CHROMA_DB_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setattr(vs, "CHUNKS_FILE", tmp_path / "chunks.pkl")
    monkeypatch.setattr(vs, "vector_store_exists", lambda: True)
    monkeypatch.setattr(vs, "load_chunks", lambda: [existing_doc])
    monkeypatch.setattr(vs, "load_vector_store", lambda: stored_vector_store)
    monkeypatch.setattr(vs, "Chroma", DummyChroma)

    returned = vs.create_vector_store([new_doc])

    assert returned is stored_vector_store
    assert stored_vector_store.added == [new_doc]
    with open(vs.CHUNKS_FILE, "rb") as f:
        assert pickle.load(f) == [existing_doc, new_doc]


def test_delete_source_from_vector_store_keeps_other_sources(monkeypatch, tmp_path):
    import pickle

    source_a = SimpleNamespace(page_content="a", metadata={"source": "alpha.pdf"})
    source_b = SimpleNamespace(page_content="b", metadata={"source": "beta.pdf"})

    class DummyVectorStore:
        def __init__(self):
            self.deleted_ids = []
            self.docs = {
                "ids": ["id-1", "id-2"],
                "metadatas": [
                    {"source": "alpha.pdf"},
                    {"source": "beta.pdf"},
                ],
            }

        def get(self, include=None):
            return self.docs

        def delete(self, ids):
            self.deleted_ids.extend(ids)
            self.docs["ids"] = [
                doc_id for doc_id in self.docs["ids"] if doc_id not in ids
            ]
            self.docs["metadatas"] = [
                meta for meta in self.docs["metadatas"] if meta.get("source") not in {"alpha.pdf"}
            ]

    dummy_store = DummyVectorStore()

    monkeypatch.setattr(vs, "CHUNKS_FILE", tmp_path / "chunks.pkl")
    monkeypatch.setattr(vs, "vector_store_exists", lambda: True)
    monkeypatch.setattr(vs, "load_chunks", lambda: [source_a, source_b])
    monkeypatch.setattr(vs, "load_vector_store", lambda: dummy_store)

    with open(vs.CHUNKS_FILE, "wb") as f:
        pickle.dump([source_a, source_b], f)

    deleted = vs.delete_source_from_vector_store("alpha.pdf")

    assert deleted == 1
    assert dummy_store.deleted_ids == ["id-1"]
    with open(vs.CHUNKS_FILE, "rb") as f:
        remaining = pickle.load(f)
    assert [doc.metadata["source"] for doc in remaining] == ["beta.pdf"]


def test_delete_source_from_vector_store_matches_full_path_to_file_name(monkeypatch, tmp_path):
    import pickle

    source_a = SimpleNamespace(page_content="a", metadata={"source": "C:/tmp/llm.pdf"})
    source_b = SimpleNamespace(page_content="b", metadata={"source": "beta.pdf"})

    class DummyVectorStore:
        def __init__(self):
            self.deleted_ids = []
            self.docs = {
                "ids": ["id-1", "id-2"],
                "metadatas": [
                    {"source": "C:/tmp/llm.pdf"},
                    {"source": "beta.pdf"},
                ],
            }

        def get(self, include=None):
            return self.docs

        def delete(self, ids):
            self.deleted_ids.extend(ids)
            self.docs["ids"] = [
                doc_id for doc_id in self.docs["ids"] if doc_id not in ids
            ]
            self.docs["metadatas"] = [
                meta for meta in self.docs["metadatas"] if Path(str(meta.get("source", ""))).name != "llm.pdf"
            ]

    dummy_store = DummyVectorStore()

    monkeypatch.setattr(vs, "CHUNKS_FILE", tmp_path / "chunks.pkl")
    monkeypatch.setattr(vs, "vector_store_exists", lambda: True)
    monkeypatch.setattr(vs, "load_chunks", lambda: [source_a, source_b])
    monkeypatch.setattr(vs, "load_vector_store", lambda: dummy_store)

    with open(vs.CHUNKS_FILE, "wb") as f:
        pickle.dump([source_a, source_b], f)

    deleted = vs.delete_source_from_vector_store("llm.pdf")

    assert deleted == 1
    assert dummy_store.deleted_ids == ["id-1"]
    with open(vs.CHUNKS_FILE, "rb") as f:
        remaining = pickle.load(f)
    assert [doc.metadata["source"] for doc in remaining] == ["beta.pdf"]


def test_ask_question_does_not_retrieve_twice(monkeypatch):
    import backend.rag_chain as rag

    call_count = {"retriever": 0}

    class DummyRetriever:
        def invoke(self, question):
            call_count["retriever"] += 1
            return [
                SimpleNamespace(
                    page_content="answer context",
                    metadata={"source_type": "PDF", "file_name": "doc.pdf", "page": 1},
                )
            ]

    dummy_retriever = DummyRetriever()

    monkeypatch.setattr(rag, "build_retriever", lambda: dummy_retriever)
    monkeypatch.setattr(rag, "format_docs", lambda docs: "answer context")
    monkeypatch.setattr(rag, "format_citations", lambda docs: ["doc.pdf (Page 1)"])
    monkeypatch.setattr(rag, "compare_documents", lambda docs: {"doc.pdf": "answer context"})

    class DummyPipeline:
        def __or__(self, other):
            return self

        def invoke(self, payload):
            return "final answer"

    class DummyPrompt:
        def __or__(self, other):
            return DummyPipeline()

    monkeypatch.setattr(rag, "llm", object())
    monkeypatch.setattr(rag, "prompt", DummyPrompt())

    result = rag.ask_question("hello")

    assert result["answer"] == "final answer"
    assert call_count["retriever"] == 1
