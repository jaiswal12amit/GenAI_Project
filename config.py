import os
from pathlib import Path
from dotenv import load_dotenv

# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

# ==========================================
# API Configuration
# ==========================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. Please add it to your .env file."
    )

# ==========================================
# Gemini Models
# ==========================================

LLM_MODEL = "gemini-2.5-flash"


# ==========================================
# Project Directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"

CHROMA_DB_DIR = BASE_DIR / "chroma_db"

ASSETS_DIR = BASE_DIR / "assets"

# Create folders automatically
UPLOAD_FOLDER.mkdir(exist_ok=True)

CHROMA_DB_DIR.mkdir(exist_ok=True)

ASSETS_DIR.mkdir(exist_ok=True)

# ==========================================
# Chunk Settings
# ==========================================

CHUNK_SIZE = 1500

CHUNK_OVERLAP = 200

# ==========================================
# Retrieval Settings
# ==========================================

TOP_K = 8

FETCH_K = 20

SEARCH_TYPE = "similarity"

LAMBDA_MULT = 0.5

# ==========================================
# Streamlit Settings
# ==========================================

PAGE_TITLE = "📚 AI Document Assistant"

PAGE_ICON = "🤖"

LAYOUT = "wide"

# ==========================================
# Chat Settings
# ==========================================

MAX_CHAT_HISTORY = 10

ENABLE_STREAMING = True