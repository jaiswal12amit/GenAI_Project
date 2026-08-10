from collections import defaultdict


def compare_documents(documents):
    """
    Group retrieved document chunks by their source.

    Returns:
        Dictionary where:
        Key   -> File name or URL
        Value -> Combined text from that source
    """

    grouped_documents = defaultdict(list)

    for document in documents:

        metadata = document.metadata

        if metadata.get("source_type") == "PDF":
            source = metadata.get("file_name", "Unknown PDF")

        elif metadata.get("source_type") == "URL":
            source = metadata.get("url", "Unknown URL")

        else:
            source = "Unknown Source"

        grouped_documents[source].append(document.page_content)

    comparison_result = {}

    for source, contents in grouped_documents.items():

        comparison_result[source] = "\n\n".join(contents)

    return comparison_result