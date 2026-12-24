from pathlib import Path

from phone_assistant.memory.approval import MemoryApprovalService
from phone_assistant.memory.glossary import GlossaryService
from phone_assistant.memory.importer import MemoryImporter
from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.memory.retrieval import MemoryRetriever


def test_memory_import_confirm_and_retrieve(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    importer = MemoryImporter(repo)
    approval = MemoryApprovalService(repo)
    fixture = Path(__file__).resolve().parent / "fixtures" / "sample_resume.txt"
    text = fixture.read_text(encoding="utf-8")
    ids = importer.import_text(text, source="resume", layer=MemoryLayer.EXPERIENCE)
    assert ids
    for item_id in ids:
        item = repo.get(item_id)
        assert item is not None
        assert item.status == MemoryStatus.PENDING
    experience_id = None
    for item_id in ids:
        item = repo.get(item_id)
        if item is not None and "latency" in item.content.lower():
            experience_id = item_id
            break
    assert experience_id is not None
    approval.confirm(experience_id)
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve_for_question("Tell me about latency improvements")
    assert results
    assert results[0].status == MemoryStatus.CONFIRMED
    assert all(item.status == MemoryStatus.CONFIRMED for item in results)


def test_search_fts_returns_empty_on_syntax_error(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Latency project",
            content="Reduced latency by 35%",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=[],
        )
    )
    assert repo.search_fts('"') == []


def test_upsert_update_does_not_duplicate_fts_hits(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    item_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Latency project",
            content="Reduced latency by 35%",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=["perf"],
        )
    )
    stored = repo.get(item_id)
    assert stored is not None
    stored.content = "Reduced latency by 40%"
    repo.upsert(stored)
    hits = repo.search_fts("latency")
    assert len(hits) == 1
    assert hits[0].id == item_id
    assert "40%" in hits[0].content


def test_glossary_hotwords_are_confirmed_titles(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    glossary = GlossaryService(repo)
    glossary.add_term("Kubernetes", note="container orchestration")
    glossary.add_term("PyTorch")
    assert glossary.hotwords() == ["PyTorch", "Kubernetes"]
    stored = repo.list()
    assert all(item.status == MemoryStatus.CONFIRMED for item in stored)
    assert all("hotword" in item.tags for item in stored)


def test_retrieve_puts_profile_first_and_excludes_call_and_unconfirmed(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    profile_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.PROFILE,
            title="Candidate profile",
            content="Backend engineer based in Shanghai",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=[],
        )
    )
    experience_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Latency project",
            content="Reduced latency by 35%",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=[],
        )
    )
    call_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.CALL,
            title="Call fact latency",
            content="HR mentioned latency during the call",
            source="review",
            status=MemoryStatus.CONFIRMED,
            tags=["review"],
        )
    )
    pending_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Pending latency",
            content="Pending latency work should stay hidden",
            source="test",
            status=MemoryStatus.PENDING,
            tags=[],
        )
    )
    results = MemoryRetriever(repo).retrieve_for_question("latency reduction", limit=3)
    result_ids = [item.id for item in results]
    assert result_ids[0] == profile_id
    assert experience_id in result_ids
    assert call_id not in result_ids
    assert pending_id not in result_ids
    assert all(item.layer != MemoryLayer.CALL for item in results)
    assert all(item.status == MemoryStatus.CONFIRMED for item in results)


def test_retrieve_for_question_returns_confirmed_only(tmp_path: Path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    pending_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Pending latency",
            content="Pending latency work should stay hidden",
            source="test",
            status=MemoryStatus.PENDING,
            tags=[],
        )
    )
    confirmed_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Confirmed latency",
            content="Confirmed latency reduction by 35%",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=[],
        )
    )
    results = MemoryRetriever(repo).retrieve_for_question("latency reduction")
    result_ids = {item.id for item in results}
    assert confirmed_id in result_ids
    assert pending_id not in result_ids
    assert all(item.status == MemoryStatus.CONFIRMED for item in results)
