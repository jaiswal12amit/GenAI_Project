import tempfile
from typing import List
from urllib.parse import urljoin, urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader


# -------------------------------
# PDF Loader
# -------------------------------

def load_pdf_documents(uploaded_files) -> List[Document]:

    documents = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        pdf_docs = loader.load()

        for doc in pdf_docs:

            # Common metadata
            doc.metadata["source"] = uploaded_file.name
            doc.metadata["source_type"] = "PDF"

            # Optional extra metadata
            doc.metadata["file_name"] = uploaded_file.name

        documents.extend(pdf_docs)

    return documents


# -------------------------------
# Download Single Web Page
# -------------------------------

def fetch_page(url):

    try:

        response = requests.get(
            url,
            timeout=10,
            verify=False,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        text = soup.get_text(separator="\n", strip=True)

        return Document(
            page_content=text,
            metadata={
                # Common metadata
                "source": url,
                "source_type": "URL",

                # Optional extra metadata
                "url": url,
            },
        )

    except Exception as e:

        import traceback

        print("=" * 80)
        print(f"ERROR while fetching URL: {url}")
        traceback.print_exc()
        print("=" * 80)

        return None

# -------------------------------
# Collect Internal Links
# -------------------------------

def collect_links(start_url, max_pages=30):

    links = set()

    domain = urlparse(start_url).netloc

    try:

        response = requests.get(
            start_url,
            timeout=10,
            verify=False,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        soup = BeautifulSoup(response.text, "html.parser")

        links.add(start_url)

        for tag in soup.find_all("a", href=True):

            full_url = urljoin(start_url, tag["href"])

            parsed = urlparse(full_url)

            if parsed.netloc == domain:
                links.add(full_url)

            if len(links) >= max_pages:
                break

    except Exception as e:

        print(e)

    return list(links)


# -------------------------------
# URL Loader
# -------------------------------

def load_url_documents(urls: List[str]) -> List[Document]:

    documents = []

    for url in urls:

        print(f"\nScanning {url}")

        links = collect_links(
            url,
            max_pages=15,
        )

        print(f"Found {len(links)} pages")

        with ThreadPoolExecutor(max_workers=8) as executor:

            futures = [
                executor.submit(fetch_page, link)
                for link in links
            ]

            for future in as_completed(futures):

                doc = future.result()

                if doc:
                    documents.append(doc)

    return documents


# -------------------------------
# Main Loader
# -------------------------------
def load_documents(uploaded_files, urls):

    documents = []

    if uploaded_files:
        documents.extend(load_pdf_documents(uploaded_files))

    if urls:
        documents.extend(load_url_documents(urls))

    print("\n" + "=" * 100)
    print("TOTAL DOCUMENTS:", len(documents))

    files = {}

    for doc in documents:
        src = doc.metadata.get("source", "Unknown")
        files[src] = files.get(src, 0) + 1

    print("\nFILES LOADED")

    for source, count in files.items():
        print(f"{source} -> {count}")

    print("=" * 100)

    return documents