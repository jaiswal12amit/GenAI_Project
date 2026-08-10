from langchain_community.retrievers import BM25Retriever

from backend.vector_store import (
    load_vector_store,
    load_chunks,
)

from config import TOP_K


class HybridRetriever:

    def __init__(self):

        # Dense Retriever (Chroma)
        vector_store = load_vector_store()

        self.dense = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": TOP_K,
            },
        )

        # BM25 Retriever
        chunks = load_chunks()

        if chunks:
            self.bm25 = BM25Retriever.from_documents(chunks)
            self.bm25.k = TOP_K
        else:
            self.bm25 = None

    def _doc_id(self, doc):

        return (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", ""),
            doc.page_content[:300],
        )

    def invoke(self, query: str):

        dense_docs = self.dense.invoke(query)

        if self.bm25:
            sparse_docs = self.bm25.invoke(query)
        else:
            sparse_docs = []

        # Merge and remove duplicates
        unique_docs = {}

        for doc in dense_docs + sparse_docs:
            unique_docs[self._doc_id(doc)] = doc

        results = list(unique_docs.values())[:TOP_K]

        # Debug Output
        print("\n" + "=" * 100)
        print("QUESTION:", query)
        print(f"Retrieved {len(results)} documents")

        for i, doc in enumerate(results, 1):
            print("\n" + "-" * 100)
            print(f"DOCUMENT {i}")
            print("Metadata:", doc.metadata)
            print("\nContent:\n")
            print(doc.page_content[:800])

        return results


def get_retriever():
    return HybridRetriever()