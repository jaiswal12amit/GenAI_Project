from operator import itemgetter

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from config import (
    GOOGLE_API_KEY,
    LLM_MODEL,
)

from backend.retriever import get_retriever
from backend.prompt import get_rag_prompt


# ==========================================
# Initialize Gemini LLM
# ==========================================

try:
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
    )
except Exception as e:
    raise RuntimeError(
        f"Failed to initialize Gemini LLM: {e}"
    ) from e


# ==========================================
# Load Prompt
# ==========================================

try:
    prompt = get_rag_prompt()
except Exception as e:
    raise RuntimeError(
        f"Failed to load RAG prompt: {e}"
    ) from e


# ==========================================
# Format Retrieved Documents
# ==========================================

def format_docs(documents):
    """
    Convert retrieved documents into a single context string.
    """

    try:
        if not documents:
            return "No relevant information was found in the uploaded documents."

        context = []

        for doc in documents:
            if hasattr(doc, "page_content") and doc.page_content:
                context.append(doc.page_content)

        return "\n\n".join(context)

    except Exception as e:
        raise RuntimeError(
            f"Failed to format retrieved documents: {e}"
        ) from e


# ==========================================
# Build Retriever
# ==========================================

def build_retriever():
    """
    Build the Hybrid Retriever.
    """

    try:
        return get_retriever()

    except Exception as e:
        raise RuntimeError(
            f"Failed to create retriever: {e}"
        ) from e


# ==========================================
# Build RAG Chain
# ==========================================

def build_rag_chain():
    """
    Create and return the RAG pipeline.
    """

    try:
        retriever = build_retriever()

        chain = (
            {
                "context": (
                    itemgetter("question")
                    | RunnableLambda(retriever.invoke)
                    | RunnableLambda(format_docs)
                ),
                "question": itemgetter("question"),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        return chain

    except Exception as e:
        raise RuntimeError(
            f"Failed to build RAG chain: {e}"
        ) from e
        
from backend.memory import (
    get_session_history,
)

from backend.citation import (
    format_citations,
)

from backend.comparison import (
    compare_documents,
)


# ==========================================
# Ask Question
# ==========================================

def ask_question(question: str, session_id: str = "default"):
    """
    Ask a question to the RAG system.

    Returns:
        {
            "answer": ...,
            "citations": ...,
            "comparison": ...
        }
    """

    try:

        history = get_session_history(session_id)

        retriever = build_retriever()
        documents = retriever.invoke(question)

        context = format_docs(documents)
        answer = (prompt | llm | StrOutputParser()).invoke(
            {
                "context": context,
                "question": question,
            }
        )

        history.add_user_message(question)
        history.add_ai_message(answer)

        citations = format_citations(documents)

        comparison = compare_documents(documents)

        return {
            "answer": answer,
            "citations": citations,
            "comparison": comparison,
        }

    except Exception as e:
        raise RuntimeError(
            f"Failed to answer question: {e}"
        ) from e


# ==========================================
# Stream Answer
# ==========================================

def stream_answer(question: str):
    """
    Stream the answer from Gemini.
    """

    try:

        chain = build_rag_chain()

        for chunk in chain.stream(
            {
                "question": question
            }
        ):
            yield chunk

    except Exception as e:
        raise RuntimeError(
            f"Streaming failed: {e}"
        ) from e


# ==========================================
# Retrieve Documents Only
# ==========================================

def retrieve_documents(question: str):
    """
    Retrieve relevant documents without generating an answer.
    """

    try:
        retriever = build_retriever()

        docs = retriever.invoke(question)

        print("\n" + "=" * 100)
        print("QUESTION:", question)
        print(f"Retrieved {len(docs)} documents")
        print("=" * 100)

        for i, doc in enumerate(docs, start=1):
            print(f"\nDOCUMENT {i}")
            print("-" * 100)

            print("Metadata:")
            print(doc.metadata)

            print("\nContent:")
            print(doc.page_content)

            print("-" * 100)

        return docs

    except Exception as e:
        raise RuntimeError(
            f"Retrieval failed: {e}"
        ) from e

# ==========================================
# Compare Sources
# ==========================================

def compare_sources(question: str):
    """
    Compare retrieved source documents.
    """

    try:

        documents = retrieve_documents(question)

        return compare_documents(documents)

    except Exception as e:
        raise RuntimeError(
            f"Comparison failed: {e}"
        ) from e


# ==========================================
# Get Citations Only
# ==========================================

def get_citations(question: str):
    """
    Return citations for retrieved documents.
    """

    try:

        documents = retrieve_documents(question)

        return format_citations(documents)

    except Exception as e:
        raise RuntimeError(
            f"Citation generation failed: {e}"
        ) from e