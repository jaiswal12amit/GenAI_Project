from langchain_core.chat_history import InMemoryChatMessageHistory

# Dictionary to store chat histories
_store = {}


def get_session_history(session_id: str):
    """
    Return the chat history for a given session.
    """

    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()

    return _store[session_id]


def clear_session_history(session_id: str):
    """
    Clear the chat history of a specific session.
    """

    if session_id in _store:
        del _store[session_id]


def clear_all_histories():
    """
    Clear all chat histories.
    """

    _store.clear()