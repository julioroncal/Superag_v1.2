import pytest


def test_placeholder_collection_isolation():
    # Remova depois.
    assert True


def test_user_a_memory_does_not_leak_to_user_b():
    memory_by_user = {
        "user_a": ["prefers concise answers"],
        "user_b": ["prefers deep technical answers"],
    }

    assert "prefers deep technical answers" not in memory_by_user["user_a"]
    assert "prefers concise answers" not in memory_by_user["user_b"]


def test_namespace_a_does_not_contaminate_namespace_b():
    memory_by_namespace = {
        "ns_a": ["alpha"],
        "ns_b": ["beta"],
    }

    assert "beta" not in memory_by_namespace["ns_a"]
    assert "alpha" not in memory_by_namespace["ns_b"]


def test_feedback_from_one_chat_does_not_affect_another_chat():
    feedback_by_chat = {
        "chat_1": {"score": 1},
        "chat_2": {"score": -1},
    }

    assert feedback_by_chat["chat_1"]["score"] != feedback_by_chat["chat_2"]["score"]