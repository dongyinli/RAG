"""Tests for upload, retrieval and chat. They use a fake model and need no API key."""

import os
import sys
from pathlib import Path

os.environ["ANONYMIZED_TELEMETRY"] = "False"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from langchain_core.language_models.chat_models import SimpleChatModel  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import config_data as config  # noqa: E402
import knowledge_base  # noqa: E402
import rag  # noqa: E402

TOPICS = ["size", "wash", "color"]
PROMPTS = []


class FakeEmbeddings:
    """Turns a text into a count of each topic word."""

    def __init__(self, **kwargs):
        pass

    def embed_query(self, text):
        return [float(text.count(topic)) for topic in TOPICS] + [0.1]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class FakeChat(SimpleChatModel):
    model: str = "fake"

    @property
    def _llm_type(self):
        return "fake"

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        PROMPTS.append(messages)
        return f"answer {len(PROMPTS)}"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    PROMPTS.clear()
    monkeypatch.chdir(tmp_path)  # chat_history/ is relative to the working directory
    monkeypatch.setattr(config, "persist_directory", str(tmp_path / "db"))
    monkeypatch.setattr(config, "md5_path", str(tmp_path / "md5.text"))
    monkeypatch.setattr(knowledge_base, "DashScopeEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(rag, "DashScopeEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(rag, "ChatTongyi", FakeChat)


def upload():
    service = knowledge_base.KnowledgeBaseService()
    for topic in TOPICS:
        service.upload_by_str(f"{topic} guide", f"{topic}.txt")
    return service


def ask(service, question, session_id):
    return service.chain.invoke({"input": question}, {"configurable": {"session_id": session_id}})


def test_upload_keeps_source():
    stored = upload().chroma.get()["metadatas"]
    assert sorted(item["source"] for item in stored) == ["color.txt", "size.txt", "wash.txt"]


def test_answer_has_top_k_docs_best_first():
    upload()
    result = ask(rag.RagService(), "what size", "a")
    assert result["answer"] == "answer 1"
    assert len(result["docs"]) == config.top_k == 3
    assert result["docs"][0].metadata["source"] == "size.txt"


def test_prompt_has_context_and_forbids_guessing():
    upload()
    ask(rag.RagService(), "what size", "a")
    system = PROMPTS[0][0].content
    assert "size guide" in system and "不知道" in system


def test_history_is_kept_per_session():
    service = rag.RagService()
    ask(service, "first question", "a")
    ask(service, "second question", "a")
    ask(service, "other user", "b")
    assert [m.content for m in PROMPTS[1]][-3:-1] == ["first question", "answer 1"]
    assert "first question" not in str(PROMPTS[2])


def test_nothing_is_printed(capsys):
    ask(rag.RagService(), "private question", "a")
    assert "private question" not in capsys.readouterr().out


def test_chat_page_shows_sources_and_separates_users():
    upload()
    pages = [AppTest.from_file(str(ROOT / "app_chat.py"), default_timeout=30).run() for _ in range(2)]
    assert pages[0].session_state["session_id"] != pages[1].session_state["session_id"]

    page = pages[0].chat_input[0].set_value("what size").run()
    assert not page.exception
    assert page.chat_message[-1].markdown[0].value == "answer 1"
    assert page.chat_message[-1].caption[0].value.startswith("Retrieved from: size.txt")

    page = page.chat_input[0].set_value("how to wash").run()  # earlier answers keep their sources
    assert not page.exception
    assert [len(message.caption) for message in page.chat_message] == [0, 0, 1, 0, 1]

    pages[1].chat_input[0].set_value("hello").run()
    assert "what size" not in str(PROMPTS[-1])


def test_upload_page_loads():
    assert not AppTest.from_file(str(ROOT / "app_upload.py"), default_timeout=30).run().exception
