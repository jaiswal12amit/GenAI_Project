def format_citations(documents):
    """
    Extract and format citations from retrieved documents.

    Returns:
        List of formatted citation strings.
    """

    citations = []
    seen = set()

    for doc in documents:

        metadata = doc.metadata

        source_type = metadata.get("source_type", "Unknown")

        if source_type == "PDF":

            file_name = metadata.get("file_name", "Unknown File")

            page = metadata.get("page", "Unknown")

            citation = f"{file_name} (Page {page})"

        elif source_type == "URL":

            url = metadata.get("url", "Unknown URL")

            citation = url

        else:

            citation = "Unknown Source"

        if citation not in seen:

            seen.add(citation)

            citations.append(citation)

    return citations