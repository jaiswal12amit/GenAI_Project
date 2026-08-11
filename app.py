# ==========================================
# Imports
# ==========================================

import time
from pathlib import Path

import streamlit as st

from config import (
    PAGE_TITLE,
    PAGE_ICON,
    LAYOUT,
)

from backend.loader import load_documents
from backend.splitter import split_documents

from backend.vector_store import (
    create_vector_store,
    load_vector_store,
    delete_vector_store,
    delete_source_from_vector_store,
    vector_store_exists,
)

from backend.rag_chain import ask_question


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
)

st.title("📚 AI Document Assistant")

st.caption(
    "Upload PDF files or website URLs and chat with your own knowledge base."
)


# ==========================================
# Session State
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = False

if "kb_created" not in st.session_state:
    st.session_state.kb_created = False

if "pending_delete_source" not in st.session_state:
    st.session_state.pending_delete_source = None

if "pending_delete_label" not in st.session_state:
    st.session_state.pending_delete_label = None


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:

    st.header("📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    url_text = st.text_area(
        "Website URLs (One URL per line)",
        height=120,
        key="url_input"
    )

    urls = [
        url.strip()
        for url in url_text.splitlines()
        if url.strip()
    ]

    st.divider()

    create_kb = st.button(
        "🚀 Create Knowledge Base",
        use_container_width=True,
    )

    view_kb = st.button(
        "📚 View Knowledge Base",
        use_container_width=True,
    )

    delete_kb = st.button(
        "🗑 Delete Knowledge Base",
        use_container_width=True,
    )

    st.divider()

    clear_chat = st.button(
        "🧹 Clear Chat",
        use_container_width=True,
    )

    st.divider()

    if vector_store_exists():
        st.success("🟢 Knowledge Base Ready")
    else:
        st.warning("🟡 No Knowledge Base Found")

    st.markdown("---")
    st.caption(
        "Powered by **Gemini 2.5 Flash**\n\n"
        "LangChain • ChromaDB • Hybrid Search"
    )
# ==========================================
# Create Knowledge Base
# ==========================================

if create_kb:

    if not uploaded_files and not urls:
        st.warning("⚠ Please upload at least one PDF or enter one URL.")
        st.stop()

    existing_kb = vector_store_exists()

    with st.spinner(
        "📚 Updating Knowledge Base..."
        if existing_kb
        else "📚 Creating Knowledge Base..."
    ):

        # ----------------------------
        # Load Documents
        # ----------------------------
        start = time.time()

        documents = load_documents(
            uploaded_files,
            urls,
        )

        load_time = time.time() - start

        st.success(
            f"📄 Loaded {len(documents)} pages in "
            f"{load_time:.2f} sec"
        )

        # ----------------------------
        # Split Documents
        # ----------------------------
        start = time.time()

        chunks = split_documents(documents)

        split_time = time.time() - start

        st.success(
            f"✂ Created {len(chunks)} chunks in "
            f"{split_time:.2f} sec"
        )

        # ----------------------------
        # Create Vector Store
        # ----------------------------
        start = time.time()

        create_vector_store(chunks)

        create_time = time.time() - start

        # Clear Streamlit cache
        st.cache_resource.clear()

        st.success(
            f"🧠 Embeddings created in "
            f"{create_time:.2f} sec"
        )

    st.session_state.kb_created = True

    st.balloons()

    if existing_kb:
        st.success("✅ New files added to the existing Knowledge Base!")
    else:
        st.success("✅ Knowledge Base Created Successfully!")



# ==========================================
# View Knowledge Base
# ==========================================

if view_kb:

    if not vector_store_exists():

        st.warning("⚠ No Knowledge Base Found.")

    else:

        try:

            vector_store = load_vector_store()

            data = vector_store.get()

            total_chunks = len(data["documents"])

            sources = {}

            for meta in data["metadatas"]:

                source = (
                    meta.get("source")
                    or meta.get("file_name")
                    or meta.get("url")
                    or "Unknown"
                )

                if source not in sources:
                    sources[source] = 0

                sources[source] += 1

            # Release Chroma object
            del vector_store

            st.subheader("📚 Knowledge Base")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "📂 Files / URLs",
                    len(sources),
                )

            with col2:
                st.metric(
                    "🧩 Total Chunks",
                    total_chunks,
                )

            st.divider()

            if st.session_state.pending_delete_source:

                label = st.session_state.pending_delete_label or st.session_state.pending_delete_source

                st.warning(
                    f"⚠️ Are you sure you want to delete **{label}** from the Knowledge Base?"
                )

                col_yes, col_no = st.columns(2)

                with col_yes:
                    if st.button("✅ Yes, delete", use_container_width=True):
                        try:
                            deleted = delete_source_from_vector_store(label)
                            st.session_state.pending_delete_source = None
                            st.session_state.pending_delete_label = None

                            if deleted:
                                st.success(f"✅ Removed {deleted} chunks from {label}")
                                st.rerun()
                            else:
                                st.warning(f"⚠ No chunks found for {label}")
                        except Exception as e:
                            st.error(f"❌ {e}")

                with col_no:
                    if st.button("❌ Cancel", use_container_width=True):
                        st.session_state.pending_delete_source = None
                        st.session_state.pending_delete_label = None
                        st.rerun()

            for source, chunk_count in sorted(sources.items()):

                source_key = f"delete_source_{abs(hash(source))}"

                col_source, col_delete = st.columns([5, 1])

                with col_source:
                    if source.startswith("http"):

                        st.info(
                            f"""
🌐 **Website**

{source}

**Chunks :** {chunk_count}
"""
                        )

                    else:

                        st.success(
                            f"""
📄 **{Path(source).name}**

**Chunks :** {chunk_count}
"""
                        )

                with col_delete:
                    delete_label = Path(source).name if not source.startswith("http") else source

                    if st.button("🗑", key=source_key, use_container_width=True):
                        st.session_state.pending_delete_source = source
                        st.session_state.pending_delete_label = delete_label
                        st.rerun()

        except Exception as e:

            st.error(f"❌ {e}")
# ==========================================
# Delete Knowledge Base
# ==========================================

if delete_kb:
    st.session_state.confirm_delete = True

if st.session_state.confirm_delete:

    st.sidebar.warning(
        "⚠️ Are you sure you want to permanently delete the Knowledge Base?"
    )

    col1, col2 = st.sidebar.columns(2)

    with col1:

        if st.button(
            "✅ Yes",
            use_container_width=True,
        ):

            # Close the confirmation immediately so it does not remain open
            # while the database is being removed.
            st.session_state.confirm_delete = False

            try:

                with st.spinner("Deleting Knowledge Base..."):

                    # Delete Vector Store
                    delete_vector_store()

                    # Clear Streamlit Cache
                    st.cache_resource.clear()

                    # Reset Session State
                    st.session_state.messages = []
                    st.session_state.kb_created = False

                st.success(
                    "✅ Knowledge Base Deleted Successfully!"
                )

                time.sleep(1)

                st.rerun()

            except Exception as e:

                st.error(f"❌ {e}")

    with col2:

        if st.button(
            "❌ Cancel",
            use_container_width=True,
        ):

            st.session_state.confirm_delete = False
            st.rerun()


# ==========================================
# Clear Chat
# ==========================================

if clear_chat:

    st.session_state.messages = []

    st.success("🧹 Chat Cleared Successfully!")

    time.sleep(0.5)

    st.rerun()


# ==========================================
# Check Knowledge Base
# ==========================================

if not vector_store_exists():

    st.info(
        """
📂 **No Knowledge Base Found**

Upload PDF files or website URLs and click **Create Knowledge Base**
to start chatting with your documents.
"""
    )

    st.stop()
# ==========================================
# Display Chat History
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# Chat Input
# ==========================================

question = st.chat_input(
    "💬 Ask anything about your Knowledge Base..."
)

# gvdcgdsdfh

if question:

    # ----------------------------
    # Store User Message
    # ----------------------------
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # ----------------------------
    # Assistant Response
    # ----------------------------
    with st.chat_message("assistant"):

        with st.spinner("🤖 Gemini is thinking..."):

            try:

                response = ask_question(question)

                answer = response["answer"]
                citations = response["citations"]
                comparison = response["comparison"]

                # ==========================
                # Answer
                # ==========================

                st.markdown(answer)

                # ==========================
                # Citations
                # ==========================

                if citations:

                    with st.expander(
                        "📚 Sources Used",
                        expanded=False,
                    ):

                        st.markdown(citations)

                # ==========================
                # Comparison
                # ==========================

                if comparison:

                    with st.expander(
                        "📄 Document Comparison",
                        expanded=False,
                    ):

                        st.markdown(comparison)

            except Exception as e:

                answer = f"❌ {e}"

                st.error(answer)

    # ----------------------------
    # Save Assistant Response
    # ----------------------------
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )


# ==========================================
# Footer
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    """
🚀 **AI Document Assistant**

Powered by:

- Gemini 2.5 Flash
- LangChain
- ChromaDB
- Hybrid Retrieval (Dense + BM25)
"""
)