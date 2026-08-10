# 📚 AI Document Assistant

An intelligent Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, **Google Gemini**, and **ChromaDB**. The application allows users to upload PDF documents, build a searchable knowledge base, and ask natural language questions with AI-powered responses.

---

## 🚀 Features

- 📄 Upload one or multiple PDF documents
- 🤖 AI-powered question answering using Google Gemini
- 🧠 Retrieval-Augmented Generation (RAG)
- ✂️ Automatic document chunking
- 🔍 Semantic search using embeddings
- 🗄️ ChromaDB vector database
- 📚 Source citations
- 📊 Multi-document comparison
- 💬 Interactive chat interface
- ⚡ Streamlit-based user interface
- ❌ Robust error handling

---

# 🏗️ Project Architecture

```
                 User
                   │
                   ▼
             Streamlit UI
                   │
                   ▼
            Upload PDF Files
                   │
                   ▼
          Document Loader
                   │
                   ▼
          Text Splitter
                   │
                   ▼
        Generate Embeddings
                   │
                   ▼
        Store in ChromaDB
                   │
                   ▼
             User Question
                   │
                   ▼
             Retriever
                   │
                   ▼
        Relevant Document Chunks
                   │
                   ▼
             Prompt Template
                   │
                   ▼
          Google Gemini LLM
                   │
                   ▼
       Answer + Citations
```

---

# 📂 Project Structure

```
AI_Document_Assistant/
│
├── app.py
├── config.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
├── backend/
│   ├── loader.py
│   ├── splitter.py
│   ├── embedding.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── prompt.py
│   ├── memory.py
│   ├── citation.py
│   ├── comparison.py
│   └── rag_chain.py
│
├── uploads/
├── chroma_db/
└── assets/
```

---

# 🛠️ Technologies Used

### Programming Language

- Python 3.11+

### Frontend

- Streamlit

### LLM

- Google Gemini 2.5 Flash

### Framework

- LangChain

### Vector Database

- ChromaDB

### Embedding Model

- Google Embeddings (`text-embedding-004`)

### PDF Processing

- PyPDF

### Environment Variables

- python-dotenv

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/AI-Document-Assistant.git

cd AI-Document-Assistant
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file.

```env
GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
```

Replace `YOUR_GEMINI_API_KEY` with your actual API key.

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 💡 How It Works

### Step 1

Upload one or more PDF documents.

↓

### Step 2

The application extracts the text.

↓

### Step 3

The text is split into smaller chunks.

↓

### Step 4

Embeddings are generated for each chunk.

↓

### Step 5

Chunks are stored in ChromaDB.

↓

### Step 6

Ask questions in natural language.

↓

### Step 7

Relevant chunks are retrieved.

↓

### Step 8

Gemini generates an answer using the retrieved context.

↓

### Step 9

The answer, citations, and document comparison are displayed.

---

# ✨ Example Questions

- What is the main objective of this document?
- Summarize Chapter 3.
- Compare the two uploaded reports.
- Explain the conclusion.
- What are the key findings?
- List all important dates.
- What recommendations are given?

---

# 📚 Backend Modules

| Module | Description |
|---------|-------------|
| loader.py | Loads PDF documents |
| splitter.py | Splits text into chunks |
| embedding.py | Creates embeddings |
| vector_store.py | Stores embeddings in ChromaDB |
| retriever.py | Retrieves relevant chunks |
| prompt.py | Defines the RAG prompt |
| rag_chain.py | Builds the complete RAG pipeline |
| memory.py | Manages chat history |
| citation.py | Formats citations |
| comparison.py | Compares retrieved documents |

---

# 📸 Screenshots

You can add screenshots here.

```
screenshots/

home.png

upload.png

chat.png
```

---

# 🚀 Future Enhancements

- 🌐 Website URL ingestion
- 📄 DOCX and TXT document support
- 🖼️ Image and table understanding
- 🎤 Voice-based document interaction
- 🔐 User authentication
- ☁️ Cloud deployment
- 📱 Mobile-friendly interface
- 📊 Analytics dashboard

---

# 👨‍💻 Author

**Amit Jaiswal**

AI & Machine Learning Enthusiast

---

# 📄 License

This project is licensed under the MIT License.

---

# ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.

---

## Thank You!