"""Tests run with RAG_DEMO_FAKE=1: deterministic fakes, no model downloads."""

import os

os.environ["RAG_DEMO_FAKE"] = "1"

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import json

import pytest

from rag_demo import ingest
from rag_demo.chain import ask, build_chain, format_hits
from rag_demo.config import get_settings
from rag_demo.retriever import Retriever


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    s = get_settings()
    s.index_dir = tmp_path_factory.mktemp("index")
    return s


@pytest.fixture(scope="module")
def _indexed(settings):
    ingest.build_index(settings)
    return settings


def test_ingest_indexes_all_docs(settings):
    store = ingest.build_index(settings)
    assert store.index.ntotal > 0


def test_chunks_carry_source_metadata(settings):
    docs = ingest.load_documents(settings)
    chunks = ingest.chunk_documents(docs, settings)
    assert chunks, "expected at least one chunk"
    assert all(c.metadata.get("source", "").endswith(".md") for c in chunks)


@pytest.mark.parametrize(
    "k,query",
    [(3, "API token expiry"), (4, "anything at all")],
    ids=["k3", "k4"],
)
def test_retriever_returns_k_hits(_indexed, k, query):
    # With FakeEmbeddings the vector space is random, so this asserts
    # structure, not which doc wins. Real-embedding quality is measured
    # by evals/eval_retrieval.py.
    r = Retriever(_indexed)
    hits = r.search(query, k=k)
    assert len(hits) == k
    assert all(h.source.endswith(".md") and h.text for h in hits)


def test_chain_answers_with_citations(_indexed):
    answer = ask("What is the max parcel weight?", _indexed)
    assert answer.text
    assert answer.sources, "expected source citations"


def test_format_hits_marks_sources_and_sections():
    from rag_demo.retriever import Hit

    out = format_hits([Hit(text="hello", source="a.md", score=0.1)])
    assert "[a.md]" in out and "hello" in out
    out_section = format_hits(
        [Hit(text="hello", source="a.md", score=0.1, section="Auth")]
    )
    assert "[a.md › Auth]" in out_section and "hello" in out_section


def test_golden_eval_runs_end_to_end(_indexed, monkeypatch):
    # The fake embedding space is random; this asserts the eval harness runs
    # end-to-end and reports a rate between 0 and 1.
    import evals.eval_retrieval as ev

    monkeypatch.setattr(ev, "THRESHOLD", 0.0)
    assert ev.main(settings=_indexed) == 0


def test_golden_file_is_well_formed():
    golden = json.loads(
        Path(__file__).resolve().parent.parent.joinpath("evals/golden.json").read_text()
    )
    assert len(golden) >= 10
    for item in golden:
        assert item["question"] and item["expected_sources"]


def test_markdown_source_loads_docs_with_citation_names():
    from rag_demo.sources import MarkdownDirectorySource

    docs = MarkdownDirectorySource(
        Path(__file__).resolve().parent.parent / "docs"
    ).load()
    assert len(docs) == 6
    assert all(d.metadata["source"].endswith(".md") for d in docs)
    assert {d.metadata["source"] for d in docs} == {
        "api-reference.md",
        "connectors.md",
        "deployment-runbook.md",
        "onboarding.md",
        "security-policy.md",
        "troubleshooting.md",
    }


def test_ingest_accepts_explicit_source(settings):
    from rag_demo.sources import MarkdownDirectorySource

    source = MarkdownDirectorySource(
        Path(__file__).resolve().parent.parent / "docs"
    )
    store = ingest.build_index(settings, source)
    assert store.index.ntotal > 0


def test_playwright_source_is_registered():
    from rag_demo.sources import SOURCES, PlaywrightDocsSource

    assert SOURCES["playwright-docs"] is PlaywrightDocsSource
    assert SOURCES["meridian"].__name__ == "MarkdownDirectorySource"


def test_rrf_fuse_rank_dedup_and_identity():
    from rag_demo.retriever import Hit, rrf_fuse

    # Scenario 1: rank order — ranked 1st in one list outranks ranked 2nd
    # elsewhere.
    a = Hit(text="doc-a", source="a.md", score=0.0)
    b = Hit(text="doc-b", source="b.md", score=0.0)
    fused = rrf_fuse([[a, b], [a]], k=2)
    assert [h.source for h in fused] == ["a.md", "b.md"]
    assert fused[0].score > fused[1].score

    # Scenario 2: dedup — same text+source fuses into one entry with the
    # summed rank score.
    a1 = Hit(text="same", source="a.md", score=0.0)
    a2 = Hit(text="same", source="a.md", score=0.0)
    fused = rrf_fuse([[a1], [a2]], k=2)
    assert len(fused) == 1
    # ranked 1st in both lists: 2 * 1/(60+1)
    assert fused[0].score == pytest.approx(2 / 61)

    # Scenario 3: identity — fusion keeps the richest chunk metadata and
    # does not mutate the caller's hits.
    dense_hit = Hit(text="same", source="a.md", score=0.1, chunk_id="a.md#s:0",
                    section="S", dense_score=0.3)
    bm25_hit = Hit(text="same", source="a.md", score=9.0)
    fused = rrf_fuse([[dense_hit], [bm25_hit]], k=1)
    assert len(fused) == 1
    assert fused[0].chunk_id == "a.md#s:0"
    assert fused[0].section == "S"
    assert fused[0].dense_score == pytest.approx(0.3)
    assert bm25_hit.dense_score is None


def test_chunks_json_written_on_ingest(_indexed):
    p = _indexed.index_dir / "chunks.json"
    assert p.exists(), "ingest should persist chunks.json for hybrid retrieval"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data and all({"text", "source", "doc_id"} <= set(c) for c in data)


def test_hybrid_bm25_finds_keyword_doc(_indexed, monkeypatch):
    # BM25 is deterministic; assert on it directly instead of the fused
    # ranking (the dense side uses random FakeEmbeddings in tests).
    monkeypatch.setenv("RAG_DEMO_RETRIEVAL", "hybrid")
    s = get_settings()
    s.index_dir = _indexed.index_dir
    r = Retriever(s)
    assert r.bm25 is not None
    hits = r._bm25_search("weight_kg", k=3)
    assert any(h.source == "api-reference.md" for h in hits)


def test_hybrid_search_returns_k_hits(_indexed, monkeypatch):
    monkeypatch.setenv("RAG_DEMO_RETRIEVAL", "hybrid")
    s = get_settings()
    s.index_dir = _indexed.index_dir
    r = Retriever(s)
    hits = r.search("weight_kg", k=3)
    assert len(hits) == 3


def test_rewrite_uses_history_with_fake_llm():
    from langchain_core.language_models.fake import FakeListLLM

    from rag_demo.rewrite import rewrite_query

    llm = FakeListLLM(responses=["What is the max parcel weight for express?"])
    out = rewrite_query(
        "what about express?",
        [("What is the max parcel weight?", "1200 kg per parcel")],
        llm,
    )
    assert out == "What is the max parcel weight for express?"


def test_reranker_import_is_lazy():
    # Importing the module must not pull in sentence_transformers/torch (CI).
    import sys

    assert "sentence_transformers" not in sys.modules
    import rag_demo.rerank  # noqa: F401

    assert "sentence_transformers" not in sys.modules


def test_ask_accepts_history(_indexed):
    answer = ask(
        "what about express?",
        _indexed,
        history=[("What is the max parcel weight?", "1200 kg per parcel")],
    )
    assert answer.text


def test_confluence_mock_loads_pages_with_acls():
    from rag_demo.sources import MockConfluenceSource

    docs = MockConfluenceSource(
        Path(__file__).resolve().parent.parent / "fixtures" / "confluence"
    ).load()
    assert len(docs) == 6
    by_source = {d.metadata["source"]: d for d in docs}
    assert "confluence:OPS/Driver pay bands FY27" in by_source
    assert "confluence:OPS/API key rotation schedule" in by_source
    assert "confluence:OPS/Incident severity levels" in by_source
    restricted = by_source["confluence:OPS/Driver pay bands FY27"]
    assert restricted.metadata["allowed_groups"] == ["ops-leads"]
    public = by_source["confluence:OPS/TMS deploy checklist"]
    assert public.metadata["allowed_groups"] == ["*"]
    assert "TMS deploy checklist" in public.page_content  # HTML was stripped


def test_html_to_text_strips_tags():
    from rag_demo.sources import html_to_text

    assert html_to_text("<h1>Title</h1><p>Some <b>bold</b> text.</p>") == "Title\n\nSome bold text."


def test_github_source_parses_tree_and_blobs(monkeypatch):
    import base64

    from rag_demo.sources import GitHubDocsSource

    tree = {"tree": [
        {"type": "blob", "path": "docs/guide.md", "sha": "abc123"},
        {"type": "blob", "path": "src/main.py", "sha": "def456"},
    ], "truncated": False}
    blob = {"content": base64.b64encode(b"# Guide\n\nHello docs.").decode()}

    def fake_api(self, path):
        return blob if "/git/blobs/" in path else tree

    monkeypatch.setattr(GitHubDocsSource, "_api", fake_api)
    docs = GitHubDocsSource(repo="owner/repo").load()
    assert len(docs) == 1  # only the .md file
    assert docs[0].metadata["source"] == "github:owner/repo/docs/guide.md"
    assert "Hello docs" in docs[0].page_content
    assert docs[0].metadata["allowed_groups"] == ["*"]


def test_github_source_truncated_tree_raises(monkeypatch):
    from rag_demo.sources import GitHubDocsSource

    monkeypatch.setattr(
        GitHubDocsSource, "_api", lambda self, path: {"tree": [], "truncated": True}
    )
    with pytest.raises(RuntimeError, match="truncated"):
        GitHubDocsSource(repo="owner/repo").load()


def test_acl_filtering_hides_restricted_hits(_indexed_confluence):
    settings, _ = _indexed_confluence
    r = Retriever(settings)
    # ops-leads sees the restricted page; ops-all does not.
    leads_hits = r.search("pay bands", k=10, user_groups=["ops-leads"])
    assert any("Driver pay bands" in h.source for h in leads_hits)
    all_hits = r.search("pay bands", k=10, user_groups=["ops-all"])
    assert not any("Driver pay bands" in h.source for h in all_hits)
    # Default-deny: no/empty groups see public docs only, never restricted.
    for groups in (None, []):
        hits = r.search("salary bands", k=10, user_groups=groups)
        assert not any("Driver pay bands" in h.source for h in hits)
        assert hits  # public docs still visible


def test_chain_prompt_never_sees_restricted_text(_indexed_confluence, monkeypatch):
    # The retrieval feeding the LLM prompt must be ACL-filtered, not just
    # the displayed sources. Echo-LLM returns the prompt it received.
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod

    settings, _ = _indexed_confluence
    monkeypatch.setattr(
        chain_mod,
        "get_llm",
        lambda s: RunnableLambda(lambda prompt: prompt.to_string()),
    )
    chain, _, groups = build_chain(settings, user_groups=["ops-all"])
    assert groups == ["ops-all"]
    assert "Driver pay bands" not in chain.invoke("pay bands")

    chain, _, _ = build_chain(settings, user_groups=["ops-leads"])
    assert "Driver pay bands" in chain.invoke("pay bands")

    # Empty groups default-deny at the chain level too.
    chain, _, groups = build_chain(settings, user_groups=[])
    assert groups == []
    assert "Driver pay bands" not in chain.invoke("pay bands")


def test_audit_log_writes_one_line_per_ask(_indexed, tmp_path, monkeypatch):
    from rag_demo.audit import log_question
    from rag_demo.chain import Answer

    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RAG_DEMO_AUDIT_LOG", str(log_path))
    s = get_settings()
    answer = Answer(text="hi", sources=["a.md"], hits=[])
    log_question(s, "hello?", answer, 12.5)
    lines = log_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["question"] == "hello?"
    assert entry["sources"] == ["a.md"]
    assert entry["latency_ms"] == 12.5
    assert "answer" not in entry  # answers not logged by default


def test_audit_log_disabled_by_default(_indexed, tmp_path, monkeypatch):
    from rag_demo.audit import log_question
    from rag_demo.chain import Answer

    monkeypatch.delenv("RAG_DEMO_AUDIT_LOG", raising=False)
    s = get_settings()
    log_question(s, "hello?", Answer(text="hi", sources=[], hits=[]), 1.0)
    # No file created anywhere we can see; just assert no crash.
    assert True


@pytest.fixture(scope="module")
def _indexed_confluence(tmp_path_factory):
    from rag_demo.sources import MockConfluenceSource

    s = get_settings()
    s.index_dir = tmp_path_factory.mktemp("index-confluence")
    ingest.build_index(
        s,
        MockConfluenceSource(
            Path(__file__).resolve().parent.parent / "fixtures" / "confluence"
        ),
    )
    return s, True


def test_incremental_ingest_skips_when_unchanged(_indexed, capsys):
    store = ingest.build_index(_indexed, incremental=True)
    assert store is None
    out = capsys.readouterr().out
    assert "up to date" in out


def test_incremental_ingest_rebuilds_when_changed(_indexed, tmp_path):
    from rag_demo.sources import MarkdownDirectorySource

    # Point a fresh docs dir at the corpus plus one new file.
    import shutil

    docs_dir = tmp_path / "docs2"
    shutil.copytree(
        Path(__file__).resolve().parent.parent / "docs", docs_dir
    )
    (docs_dir / "extra.md").write_text("# Extra\n\nBrand new content here.")
    s = get_settings()
    s.index_dir = tmp_path / "index-incr"
    source = MarkdownDirectorySource(docs_dir)
    store1 = ingest.build_index(s, source)
    n1 = store1.index.ntotal
    store2 = ingest.build_index(s, source, incremental=True)
    assert store2 is None  # unchanged since the just-finished build
    (docs_dir / "extra.md").write_text("# Extra\n\nChanged content now.")
    store3 = ingest.build_index(s, source, incremental=True)
    assert store3 is not None
    assert store3.index.ntotal == n1  # same file count, rebuilt


def test_manifest_written_on_ingest(_indexed):
    manifest = json.loads(
        (_indexed.index_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["documents"]
    assert all("sha256" in v for v in manifest["documents"].values())


def test_stream_ask_yields_tokens_then_answer(_indexed):
    from rag_demo.chain import stream_ask

    events = list(stream_ask("What is the max parcel weight?", _indexed))
    tokens = [e["token"] for e in events if "token" in e]
    answers = [e["answer"] for e in events if "answer" in e]
    assert tokens and "".join(tokens)
    assert len(answers) == 1
    assert answers[0].text == "".join(tokens)
    assert answers[0].sources


def test_stream_ask_close_abandons_chain_stream(monkeypatch, _indexed):
    """Closing the stream_ask generator mid-stream closes the underlying
    chain stream, so a disconnected client stops the model call instead
    of letting generation run on. Tokens are 60 chars so the head buffer
    flushes mid-stream (four pulls reach 200 chars); closing after the
    second yielded token must leave the fifth token unpulled."""
    from rag_demo.chain import stream_ask

    class FakeChain:
        def __init__(self):
            self.pulls = 0
            self.closed = False

        # Main's Langfuse tracing (#55) passes config= to both calls, so
        # the fake accepts (and ignores) it like the real chain does.
        def stream(self, question, config=None):
            try:
                for _ in range(5):
                    self.pulls += 1
                    yield "x" * 60
            except GeneratorExit:
                self.closed = True
                raise

        def invoke(self, question, config=None):
            return "unused"

    class FakeRetriever:
        last_candidates = 0
        last_floor_dropped = 0

        def search(self, *a, **k):
            return []

    fake = FakeChain()
    monkeypatch.setattr(
        "rag_demo.chain.build_chain",
        lambda *a, **k: (fake, FakeRetriever(), ["*"]),
    )
    gen = stream_ask("What is the max parcel weight?", _indexed)
    assert "token" in next(gen)
    assert "token" in next(gen)
    gen.close()
    assert fake.closed is True
    assert fake.pulls == 4


def test_system_prompt_handles_small_talk():
    from rag_demo.chain import SYSTEM

    assert "greetings" in SYSTEM and "briefly and naturally" in SYSTEM


def test_cli_keeps_history(monkeypatch):
    import rag_demo.cli as cli

    inputs = iter(["first question", "/quit"])
    outputs = []
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr("builtins.print", lambda *a, **k: outputs.append(" ".join(map(str, a))))
    monkeypatch.setenv("RAG_DEMO_FAKE", "1")
    # Run against a fake settings with no index needed — ask() is monkeypatched.
    from rag_demo.chain import Answer

    monkeypatch.setattr(
        cli, "ask", lambda q, settings, history=None: Answer(text="ok", sources=[], hits=[])
    )
    cli.main()
    assert any("ok" in o for o in outputs)


def _fixture(name):
    return Path(__file__).resolve().parent / "fixtures" / name


def _extract_fixture_bytes(filename):
    """Fixture bytes for the extract-format matrix (mirrors the repo's
    supported formats)."""
    if filename.endswith(".txt"):
        return b"# Sample\n\nHello from the text fixture."
    if filename.endswith(".pdf"):
        return _make_pdf_bytes("Hello from the pdf fixture.")
    if filename.endswith(".docx"):
        import io

        from docx import Document

        buf = io.BytesIO()
        doc = Document()
        doc.add_paragraph("Hello from the docx fixture.")
        doc.save(buf)
        return buf.getvalue()
    raise AssertionError(f"no extract fixture for {filename}")


@pytest.mark.parametrize(
    "filename,expected_snippet",
    [
        ("sample.txt", "Hello from the text fixture"),
        ("sample.pdf", "Hello from the pdf fixture"),
        ("notes.docx", "Hello from the docx fixture"),
    ],
    ids=["txt", "pdf", "docx"],
)
def test_extract_supported_formats(filename, expected_snippet):
    from rag_demo.extract import extract_text

    text = extract_text(filename, _extract_fixture_bytes(filename))
    assert expected_snippet in text


def _make_pdf_bytes(text: str) -> bytes:
    """Minimal valid PDF with extractable text (proper xref table)."""
    stream_body = b"BT /F1 12 Tf 20 100 Td (%s) Tj ET\n" % text.encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream_body) + stream_body + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = [b"%PDF-1.4"]
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(sum(len(x) + 1 for x in out))
        out += [b"%d 0 obj" % i, body, b"endobj"]
    xref_pos = sum(len(x) + 1 for x in out)
    out.append(b"xref")
    out.append(b"0 %d" % (len(objs) + 1))
    out.append(b"0000000000 65535 f ")
    out += [b"%010d 00000 n " % off for off in offsets]
    out.append(b"trailer << /Size %d /Root 1 0 R >>" % (len(objs) + 1))
    out += [b"startxref", str(xref_pos).encode(), b"%%EOF"]
    return b"\n".join(out)


def test_extract_csv_renders_table():
    from rag_demo.extract import extract_text

    text = extract_text("data.csv", b"name,role\nada,engineer\ngrace,lead\n")
    assert "| name | role |" in text
    assert "ada" in text


def test_extract_unsupported_format_raises():
    from rag_demo.extract import UnsupportedFormat, extract_text

    with pytest.raises(UnsupportedFormat):
        extract_text("evil.exe", b"MZ...")


def test_retriever_accepts_injected_store(_indexed):
    from langchain_community.vectorstores import FAISS

    from rag_demo.config import get_embeddings
    from rag_demo.retriever import Retriever

    store = FAISS.from_texts(
        ["injected document about wombats"],
        get_embeddings(_indexed),
        metadatas=[{"source": "upload:test.txt", "allowed_groups": ["*"]}],
    )
    r = Retriever(_indexed, store=store, chunks=[
        {"text": "injected document about wombats", "source": "upload:test.txt",
         "allowed_groups": ["*"]}
    ])
    hits = r.search("wombats", k=1)
    assert hits and hits[0].source == "upload:test.txt"


def test_regression_runner_passes_end_to_end(_indexed, monkeypatch):
    # Fake tier: proves the full ask() pipeline runs for every standard
    # prompt (retrieval + chain + citations). Deterministic by design.
    import evals.regression as reg

    assert reg.main(settings=_indexed) == 0


def test_regression_cases_are_well_formed():
    cases = json.loads(
        Path(__file__).resolve().parent.parent.joinpath(
            "evals/regression_cases.json"
        ).read_text()
    )
    assert len(cases) >= 8
    for case in cases:
        assert case["id"] and case["question"]


def test_feedback_log_appends_vote(tmp_path, monkeypatch):
    from rag_demo.audit import log_feedback

    monkeypatch.setenv("RAG_DEMO_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    s = get_settings()
    log_feedback(s, "How do I create a shipment?", "up")
    log_feedback(s, "What is the CEO's color?", "down")
    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first["vote"] == "up" and "shipment" in first["question"]
    assert second["vote"] == "down" and first["ts"]


def test_fallback_marker_detection():
    from rag_demo.chain import is_fallback_answer

    assert is_fallback_answer("🌐 General knowledge (not from your corpus). Paris is…")
    assert is_fallback_answer("General knowledge: Paris is the capital of France.")
    assert not is_fallback_answer("Based on the indexed docs: see the cited sources below.")
    assert not is_fallback_answer("Tokens are valid for 90 days [api-reference.md].")


def test_hybrid_system_prompt_selected_by_setting(_indexed, monkeypatch):
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod

    monkeypatch.setattr(
        chain_mod, "get_llm",
        lambda s: RunnableLambda(lambda prompt: prompt.to_string()),
    )
    _indexed.hybrid_fallback = True
    chain, _, _ = build_chain(_indexed)
    assert "general knowledge" in chain.invoke("What is the capital of France?").lower()

    _indexed.hybrid_fallback = False
    chain, _, _ = build_chain(_indexed)
    assert "ONLY the context" in chain.invoke("What is the capital of France?")


def test_ask_marks_fallback_answer_ungrounded(_indexed, monkeypatch):
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod

    monkeypatch.setattr(
        chain_mod, "get_llm",
        lambda s: RunnableLambda(
            lambda prompt: "🌐 General knowledge (not from your corpus). Paris."
        ),
    )
    _indexed.hybrid_fallback = True
    ans = ask("What is the capital of France?", _indexed)
    assert ans.grounded is False
    assert ans.text.startswith("🌐")


def test_general_knowledge_answer_retries_once_on_empty():
    from rag_demo.chain import general_knowledge_answer

    replies = iter(["", "No. Tomorrow is a regular working day."])

    class SeqLLM:
        def invoke(self, prompt):
            return next(replies)

    out = general_knowledge_answer("Is it a holiday tomorrow?", SeqLLM())
    assert out == (
        "🌐 General knowledge (not from your corpus).\n"
        "No. Tomorrow is a regular working day."
    )


def test_general_knowledge_answer_never_returns_bare_banner():
    from rag_demo.chain import general_knowledge_answer

    class EmptyLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            self.calls += 1
            return ""

    llm = EmptyLLM()
    out = general_knowledge_answer("Is it a holiday tomorrow?", llm)
    assert llm.calls == 2, "expected exactly one retry"
    assert out.startswith("🌐 General knowledge (not from your corpus).\n")
    assert "couldn't come up with an answer" in out
    assert out.strip() != "🌐 General knowledge (not from your corpus)."


def test_general_knowledge_answer_retries_think_only_output():
    from rag_demo.chain import general_knowledge_answer

    replies = iter(
        ["<think>Let me think about holidays.</think>", "No. It is not a holiday."]
    )

    class SeqLLM:
        def invoke(self, prompt):
            return next(replies)

    out = general_knowledge_answer("Is it a holiday tomorrow?", SeqLLM())
    assert out == (
        "🌐 General knowledge (not from your corpus).\nNo. It is not a holiday."
    )


def test_ask_bare_banner_triggers_general_knowledge_fallback(_indexed, monkeypatch):
    """A chain reply that is only the banner line falls back to a fresh
    general-knowledge answer instead of reaching the user bare."""
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod

    calls = {"n": 0}

    def canned(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return "🌐 General knowledge (not from your corpus)."
        return "No. Tomorrow is a regular working day."

    monkeypatch.setattr(chain_mod, "get_llm", lambda s: RunnableLambda(canned))
    _indexed.hybrid_fallback = True
    ans = ask("Is it a holiday tomorrow?", _indexed)
    assert calls["n"] == 2
    assert ans.text.startswith("🌐 General knowledge (not from your corpus).\n")
    assert "regular working day" in ans.text
    assert ans.grounded is False


def test_stream_ask_bare_banner_triggers_general_knowledge_fallback(
    _indexed, monkeypatch
):
    """Same as above on the streaming path: tokens still equal the answer."""
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod
    from rag_demo.chain import stream_ask

    class FakeChain:
        def stream(self, question, config=None):
            yield "🌐 General knowledge "
            yield "(not from your corpus)."

        def invoke(self, question, config=None):
            return "unused"

    class FakeRetriever:
        last_candidates = 0
        last_floor_dropped = 0

        def search(self, *a, **k):
            return []

    monkeypatch.setattr(
        "rag_demo.chain.build_chain",
        lambda *a, **k: (FakeChain(), FakeRetriever(), ["*"]),
    )
    monkeypatch.setattr(
        chain_mod, "get_llm",
        lambda s: RunnableLambda(
            lambda prompt: "No. Tomorrow is a regular working day."
        ),
    )
    _indexed.hybrid_fallback = True
    events = list(stream_ask("Is it a holiday tomorrow?", _indexed))
    tokens = [e["token"] for e in events if "token" in e]
    answers = [e["answer"] for e in events if "answer" in e]
    assert len(answers) == 1
    assert answers[0].text == "".join(tokens)
    assert answers[0].text.startswith("🌐 General knowledge (not from your corpus).\n")
    assert "regular working day" in answers[0].text
    assert answers[0].grounded is False


def test_stream_ask_bare_banner_after_think_block_keeps_token_invariant(
    _indexed, monkeypatch
):
    """A think block flushes the banner head before the stream ends bare;
    the fallback must send only the unseen suffix, not the banner twice."""
    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod
    from rag_demo.chain import stream_ask

    class FakeChain:
        def stream(self, question, config=None):
            yield "<think>Let me think about holidays.</think>"
            yield "🌐 General knowledge (not from your corpus)."

        def invoke(self, question, config=None):
            return "unused"

    class FakeRetriever:
        last_candidates = 0
        last_floor_dropped = 0

        def search(self, *a, **k):
            return []

    monkeypatch.setattr(
        "rag_demo.chain.build_chain",
        lambda *a, **k: (FakeChain(), FakeRetriever(), ["*"]),
    )
    monkeypatch.setattr(
        chain_mod, "get_llm",
        lambda s: RunnableLambda(
            lambda prompt: "No. Tomorrow is a regular working day."
        ),
    )
    _indexed.hybrid_fallback = True
    events = list(stream_ask("Is it a holiday tomorrow?", _indexed))
    tokens = [e["token"] for e in events if "token" in e]
    answers = [e["answer"] for e in events if "answer" in e]
    assert len(answers) == 1
    assert answers[0].text == "".join(tokens)
    assert answers[0].text.count("🌐") == 1, "banner must not be doubled"
    assert "regular working day" in answers[0].text


def test_rewrite_strips_think_blocks():
    from rag_demo.rewrite import rewrite_query

    class FakeLLM:
        def invoke(self, prompt):
            return "<think>Let me think about this.</think>\nWhat is the max parcel weight for express?"

    out = rewrite_query(
        "what about express?",
        [("What is the max parcel weight?", "1200 kg per parcel")],
        FakeLLM(),
    )
    assert out == "What is the max parcel weight for express?"
    assert "<think>" not in out


def test_rewrite_no_history_is_passthrough():
    from rag_demo.rewrite import rewrite_query

    assert rewrite_query("hello?", [], llm=None) == "hello?"


def test_ocr_available_returns_bool():
    from rag_demo.ocr import ocr_available

    assert isinstance(ocr_available(), bool)


def test_ocr_pdf_helpful_error_without_backend(monkeypatch):
    import sys

    from rag_demo.ocr import ocr_pdf

    # Simulate missing Python wrappers: imports fail -> clear RuntimeError.
    monkeypatch.setitem(sys.modules, "pdf2image", None)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    with pytest.raises(RuntimeError, match="tesseract and poppler"):
        ocr_pdf(b"not a real pdf")


def test_ocr_image_helpful_error_without_backend(monkeypatch):
    import sys

    from rag_demo.ocr import ocr_image

    # Simulate missing Python wrappers: imports fail -> clear RuntimeError.
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    with pytest.raises(RuntimeError) as excinfo:
        ocr_image(b"\x89PNG\r\n\x1a\nfake")
    assert "tesseract" in str(excinfo.value)
    # Images never need poppler — the hint must not send users after it.
    assert "poppler" not in str(excinfo.value)


def test_ocr_image_available_returns_bool():
    from rag_demo.ocr import ocr_image_available

    assert isinstance(ocr_image_available(), bool)


def test_ocr_image_reads_text(monkeypatch):
    import io

    import pytesseract
    from PIL import Image

    from rag_demo.ocr import ocr_image

    # A real PNG (written by Pillow) with the OCR call stubbed out, so no
    # tesseract binary is needed.
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda img, config, output_type: _image_to_data_dict(
            [("hello", 90), ("from", 92), ("photo", 88)]
        ),
    )
    assert ocr_image(buf.getvalue()) == "hello from photo"


def _image_to_data_dict(words):
    """Build a pytesseract image_to_data dict from (text, conf) pairs,
    all on one line."""
    n = len(words)
    return {
        "level": [5] * n,
        "page_num": [1] * n,
        "block_num": [1] * n,
        "par_num": [1] * n,
        "line_num": [1] * n,
        "word_num": list(range(1, n + 1)),
        "left": [0] * n,
        "top": [0] * n,
        "width": [10] * n,
        "height": [10] * n,
        "conf": [str(c) for _, c in words],
        "text": [w for w, _ in words],
    }


def test_ocr_image_prefers_higher_confidence_psm(monkeypatch):
    import io

    import pytesseract
    from PIL import Image

    from rag_demo.ocr import ocr_image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    seen_configs = []

    def fake_data(img, config, output_type):
        seen_configs.append(config)
        if "--psm 6" in config:
            return _image_to_data_dict([("frag", 20), ("ments", 25)])
        return _image_to_data_dict([("hello", 90), ("from", 92), ("photo", 88)])

    monkeypatch.setattr(pytesseract, "image_to_data", fake_data)
    assert ocr_image(buf.getvalue()) == "hello from photo"
    assert any("--psm 6" in c for c in seen_configs)
    assert any("--psm 11" in c for c in seen_configs)


def test_ocr_image_low_coherence_raises_retake_hint(monkeypatch):
    import io

    import pytesseract
    from PIL import Image

    from rag_demo.ocr import ocr_image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    # Fragments at low confidence, like a phone photo of a screen.
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda img, config, output_type: _image_to_data_dict(
            [("sctop", 30), ("crct", 25), ("1", 40), ("|", 15), ("ta", 35)]
        ),
    )
    with pytest.raises(RuntimeError) as excinfo:
        ocr_image(buf.getvalue())
    assert "could not be read reliably" in str(excinfo.value)
    assert "screenshot" in str(excinfo.value)


def test_ocr_image_sparse_high_confidence_passes(monkeypatch):
    import io

    import pytesseract
    from PIL import Image

    from rag_demo.ocr import ocr_image

    # A sparse whiteboard with only 5 words must not be rejected: the
    # gate is on confidence, not word count.
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda img, config, output_type: _image_to_data_dict(
            [("Q3", 95), ("targets", 96), ("Ship", 94), ("by", 95), ("Friday", 96)]
        ),
    )
    assert ocr_image(buf.getvalue()) == "Q3 targets Ship by Friday"


def test_ocr_image_preprocesses_to_grayscale(monkeypatch):
    import io

    import pytesseract
    from PIL import Image

    from rag_demo.ocr import ocr_image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    seen_modes = []

    def fake_data(img, config, output_type):
        seen_modes.append(img.mode)
        return _image_to_data_dict([("hello", 90)])

    monkeypatch.setattr(pytesseract, "image_to_data", fake_data)
    ocr_image(buf.getvalue())
    assert seen_modes and all(mode == "L" for mode in seen_modes)


def _render_text_image(lines, size=28):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=size)
    except Exception:
        font = ImageFont.load_default()
    pad = 30
    width = 1200
    height = pad * 2 + len(lines) * (size + 10)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    y = pad
    for line in lines:
        draw.text((pad, y), line, fill=0, font=font)
        y += size + 10
    return img


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="tesseract binary not installed"
)
def test_ocr_image_reads_rendered_text():
    import io

    from rag_demo.ocr import ocr_image

    img = _render_text_image(
        [
            "The quarterly review covers sales and support.",
            "Revenue grew twelve percent while churn fell.",
        ]
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text = ocr_image(buf.getvalue())
    assert "quarterly review" in text
    assert "Revenue grew" in text


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="tesseract binary not installed"
)
def test_ocr_image_degraded_text_still_passes():
    import io

    from PIL import Image

    from rag_demo.ocr import ocr_image

    # A half-size rendering: degraded but real text, mean confidence
    # ~60, must clear the coherence gate.
    img = _render_text_image(
        ["playwright-framework/", "package.json", "environment.ts"]
    )
    img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text = ocr_image(buf.getvalue())
    assert "playwright-framework" in text


def test_extract_jpg_routes_to_ocr():
    from unittest.mock import patch

    from rag_demo.extract import extract_text, extract_text_with_meta

    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 16
    with patch("rag_demo.ocr.ocr_image", return_value="photo text"):
        assert extract_text("photo.jpg", jpeg) == "photo text"
        text, extractor = extract_text_with_meta("photo.jpg", jpeg)
        assert text == "photo text"
        assert extractor == "ocr"


def test_extract_png_routes_to_ocr():
    from unittest.mock import patch

    from rag_demo.extract import extract_text_with_meta

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    with patch("rag_demo.ocr.ocr_image", return_value="screenshot text"):
        text, extractor = extract_text_with_meta("shot.PNG", png)
        assert text == "screenshot text"
        assert extractor == "ocr"


# --- Phase 1 (S1): cached models/indexes ---------------------------------
# The counting factory stands in for the real embeddings constructor:
# every construction is counted, so these tests prove single construction
# across repeated questions instead of merely asserting object identity.


def _counting_embeddings(monkeypatch):
    """Patch rag_demo.caching.get_embeddings with a counting fake factory.

    Returns (calls, factory) where calls is a one-element list holding the
    construction count. Only the caching module's reference is patched;
    ingest (which builds the fixture index) keeps the real fake path.
    """
    from langchain_core.embeddings import FakeEmbeddings

    calls = [0]

    def factory(settings):
        calls[0] += 1
        return FakeEmbeddings(size=384)

    monkeypatch.setattr("rag_demo.caching.get_embeddings", factory)
    monkeypatch.delenv("RAG_DEMO_NO_CACHE", raising=False)
    return calls


def test_cached_retriever_constructed_once_across_two_questions(
    _indexed, monkeypatch
):
    """Phase 1 core: embeddings built once across two ask() calls that
    share the cached retriever (plus episodic reuse adds no construction)."""
    from rag_demo.caching import (
        clear_cache,
        get_cached_episodic_memory,
        get_cached_retriever,
    )
    from rag_demo.chain import ask

    calls = _counting_embeddings(monkeypatch)
    clear_cache()

    retriever = get_cached_retriever(_indexed)
    assert calls[0] == 1, "expected one embeddings construction for the retriever"

    # Episodic memory reuses the cached embeddings object — no new build.
    memory = get_cached_episodic_memory(_indexed)
    assert get_cached_episodic_memory(_indexed) is memory
    assert calls[0] == 1, "episodic memory must reuse the cached embeddings"

    # Two questions through the same cached retriever: still one build.
    ans1 = ask("What is the max parcel weight?", _indexed, retriever=retriever)
    ans2 = ask("How long are API tokens valid?", _indexed, retriever=retriever)
    assert ans1.text and ans2.text
    assert calls[0] == 1, "embeddings must be constructed once across questions"


def test_ask_reuses_cached_retriever_by_default(_indexed, monkeypatch):
    """(b): ask() with no explicit retriever uses the cached retriever,
    so a second question pays no second embeddings construction."""
    from rag_demo.caching import clear_cache
    from rag_demo.chain import ask

    calls = _counting_embeddings(monkeypatch)
    clear_cache()

    ans1 = ask("What is the max parcel weight?", _indexed)
    ans2 = ask("How long are API tokens valid?", _indexed)
    assert ans1.text and ans2.text
    assert ans1.sources and ans2.sources
    assert calls[0] == 1, "second question must reuse the loaded index"


def _counting_search(monkeypatch):
    """Patch Retriever.search with a counting wrapper.

    Returns a dict with the call count and the hits of the latest call.
    """
    from rag_demo.retriever import Retriever

    calls = {"n": 0, "hits": []}
    orig = Retriever.search

    def counting(self, query, *args, **kwargs):
        calls["n"] += 1
        result = orig(self, query, *args, **kwargs)
        calls["hits"] = result
        return result

    monkeypatch.setattr(Retriever, "search", counting)
    return calls


def test_ask_retrieves_once_per_question(_indexed, monkeypatch):
    """(c): one retrieval per question. The citations reuse the hits
    generation already retrieved instead of searching again."""
    from rag_demo.caching import clear_cache
    from rag_demo.chain import ask

    calls = _counting_search(monkeypatch)
    clear_cache()

    answer = ask("What is the max parcel weight?", _indexed)
    assert calls["n"] == 1, "expected exactly one retrieval per question"
    assert answer.hits == calls["hits"]
    assert answer.sources == sorted({h.source for h in calls["hits"]})


def test_stream_ask_retrieves_once_per_question(_indexed, monkeypatch):
    """(c), streaming variant: same single-retrieval guarantee."""
    from rag_demo.caching import clear_cache
    from rag_demo.chain import stream_ask

    calls = _counting_search(monkeypatch)
    clear_cache()

    events = list(stream_ask("What is the max parcel weight?", _indexed))
    answers = [e["answer"] for e in events if "answer" in e]
    assert len(answers) == 1
    assert calls["n"] == 1, "expected exactly one retrieval per question"
    assert answers[0].hits == calls["hits"]


def test_cached_retriever_same_settings_returns_same_object(
    _indexed, monkeypatch
):
    from rag_demo.caching import clear_cache, get_cached_retriever

    _counting_embeddings(monkeypatch)
    clear_cache()

    first = get_cached_retriever(_indexed)
    second = get_cached_retriever(_indexed)
    assert first is second


def test_cached_retriever_cleared_by_clear_cache(_indexed, monkeypatch):
    from rag_demo.caching import clear_cache, get_cached_retriever

    calls = _counting_embeddings(monkeypatch)
    clear_cache()

    first = get_cached_retriever(_indexed)
    clear_cache()
    second = get_cached_retriever(_indexed)
    assert first is not second
    assert calls[0] == 2


def test_no_cache_bypass_constructs_fresh_each_time(_indexed, monkeypatch):
    from rag_demo.caching import clear_cache, get_cached_retriever

    calls = _counting_embeddings(monkeypatch)
    monkeypatch.setenv("RAG_DEMO_NO_CACHE", "1")
    clear_cache()

    first = get_cached_retriever(_indexed)
    second = get_cached_retriever(_indexed)
    assert first is not second
    assert calls[0] == 2, "NO_CACHE must bypass the cache entirely"


def test_cache_key_separates_embedding_model(_indexed, monkeypatch):
    import dataclasses

    from rag_demo.caching import clear_cache, get_cached_retriever

    calls = _counting_embeddings(monkeypatch)
    clear_cache()

    base = get_cached_retriever(_indexed)
    assert calls[0] == 1

    # Same settings again: cached, no new construction.
    assert get_cached_retriever(_indexed) is base
    assert calls[0] == 1

    # Different embedding model: a different key, so a fresh construction.
    other = dataclasses.replace(_indexed, embedding_model="other-model")
    assert get_cached_retriever(other) is not base
    assert calls[0] == 2


def test_search_docs_tool_accepts_injected_retriever():
    from rag_demo.agent import _search_docs_tool
    from rag_demo.retriever import Hit

    class StubRetriever:
        def search(self, query, k=None):
            return [Hit(text="injected passage", source="stub.md", score=0.1)]

    out = _search_docs_tool("anything", retriever=StubRetriever())
    assert "injected passage" in out and "[stub.md]" in out


def test_search_docs_tool_default_path_constructs_retriever(_indexed):
    from rag_demo.agent import _search_docs_tool

    out = _search_docs_tool("API token expiry", settings=_indexed)
    assert isinstance(out, str) and out


# ---------------------------------------------------------------- Phase 2 (S3)


class _Msg:
    """Minimal stand-in for an LLM response chunk (has .content)."""

    def __init__(self, content):
        self.content = content


class _ScriptedLLM:
    """Fake LLM returning scripted responses by prompt type.

    Planning prompts get plan_json, observation prompts get observation_json,
    everything else (synthesis) gets synthesis_text. Records every prompt
    so tests can assert which LLM calls did (or did not) happen.
    """

    def __init__(self, plan_json, observation_json, synthesis_text):
        self.plan_json = plan_json
        self.observation_json = observation_json
        self.synthesis_text = synthesis_text
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if "research planner" in prompt:
            return _Msg(self.plan_json)
        if "evaluating retrieved evidence" in prompt:
            return _Msg(self.observation_json)
        return _Msg(self.synthesis_text)

    def stream(self, prompt):
        text = self.invoke(prompt).content
        half = len(text) // 2
        yield _Msg(text[:half])
        yield _Msg(text[half:])


def _patch_agent_tools(monkeypatch, llm):
    import rag_demo.agent as agent_mod

    monkeypatch.setattr(agent_mod, "get_llm", lambda settings: llm)
    monkeypatch.setattr(
        agent_mod,
        "_search_docs_tool",
        lambda query, settings=None, retriever=None: "[doc.md]\npassage",
    )
    monkeypatch.setattr(agent_mod, "_search_web_tool", lambda query: "[web]\nresult")
    return agent_mod


def test_agent_parallel_dispatch_preserves_order():
    """Phase 2 (S3): concurrent search dispatch keeps plan order."""
    import threading
    import time

    from rag_demo.agent import _dispatch_plan

    plan = [
        {"tool": "search_docs", "query": "first"},
        {"tool": "search_web", "query": "second"},
        {"tool": "search_docs", "query": "third"},
    ]
    # Staggered sleeps: the first step finishes LAST. A sequential run
    # returns plan order trivially; a parallel run must still return it
    # (executor.map preserves submission order).
    delays = {"first": 0.30, "second": 0.10, "third": 0.05}
    active = {"n": 0, "peak": 0}
    lock = threading.Lock()

    def dispatch(tool, query):
        with lock:
            active["n"] += 1
            active["peak"] = max(active["peak"], active["n"])
        try:
            time.sleep(delays[query])
            return f"{tool}:{query}"
        finally:
            with lock:
                active["n"] -= 1

    results = _dispatch_plan(plan, dispatch)
    assert results == ["search_docs:first", "search_web:second", "search_docs:third"]
    assert active["peak"] > 1, "expected overlapping dispatch calls"


def test_agent_iteration_budget_adds_uncertainty_note(monkeypatch, settings):
    """Phase 2 (S3): hitting the iteration cap stops with a note, not silence."""
    import rag_demo.agent as agent_mod

    not_sufficient = json.dumps({
        "sufficient": False,
        "gaps": ["still missing"],
        "refined_queries": [{"tool": "search_docs", "query": "API token expiry"}],
    })
    llm = _ScriptedLLM(
        json.dumps([{"tool": "search_docs", "query": "API token expiry"}]),
        not_sufficient,
        "Partial synthesized answer.",
    )
    _patch_agent_tools(monkeypatch, llm)
    answer = agent_mod.agentic_ask("API token expiry", settings, max_iterations=2)
    assert "Partial synthesized answer." in answer.text
    assert "budget" in answer.text.lower()
    assert "partial evidence" in answer.text.lower()


def test_agent_wall_clock_budget_stops_early(monkeypatch, settings):
    """Phase 2 (S3): an exhausted wall-clock budget stops before iterating."""
    import rag_demo.agent as agent_mod

    not_sufficient = json.dumps({
        "sufficient": False,
        "gaps": ["still missing"],
        "refined_queries": [{"tool": "search_docs", "query": "API token expiry"}],
    })
    llm = _ScriptedLLM(
        json.dumps([{"tool": "search_docs", "query": "API token expiry"}]),
        not_sufficient,
        "Partial synthesized answer.",
    )
    _patch_agent_tools(monkeypatch, llm)
    answer = agent_mod.agentic_ask("API token expiry", settings, budget_seconds=0)
    assert "budget" in answer.text.lower()
    assert "partial evidence" in answer.text.lower()


def test_agentic_ask_uses_passed_plan_without_replanning(monkeypatch, settings):
    """Phase 2 (S3): a pre-built plan skips the agent's own planning call."""
    import rag_demo.agent as agent_mod

    sufficient = json.dumps({"sufficient": True, "gaps": [], "refined_queries": []})
    llm = _ScriptedLLM("{}", sufficient, "Answer from approved plan.")
    _patch_agent_tools(monkeypatch, llm)
    answer = agent_mod.agentic_ask(
        "API token expiry",
        settings,
        plan=[{"tool": "search_docs", "query": "approved query"}],
    )
    assert "Answer from approved plan." in answer.text
    assert not any(
        "research planner" in p for p in llm.prompts
    ), "passed plan must skip the planning LLM call"


def test_stream_agentic_ask_yields_tokens_then_answer(_indexed):
    """Phase 2 (S3): streamed synthesis yields tokens, then one final answer."""
    from rag_demo.agent import stream_agentic_ask
    from rag_demo.retriever import Retriever

    events = list(stream_agentic_ask(
        "What is the max parcel weight?",
        _indexed,
        retriever=Retriever(_indexed),
    ))
    tokens = [e["token"] for e in events if "token" in e]
    answers = [e["answer"] for e in events if "answer" in e]
    assert tokens and "".join(tokens)
    assert len(answers) == 1
    assert answers[0].text == "".join(tokens)
    assert answers[0].sources


def test_phase3_default_pipeline(monkeypatch):
    """Phase 3 (A1): defaults are hybrid retrieval, top_k=8, rerank on.

    Env overrides still win exactly as before, and under RAG_DEMO_FAKE=1
    the rerank default stays off so the fake tier never touches
    sentence_transformers/torch.
    """
    from rag_demo.config import Settings

    # Real (non-fake) defaults: all three override envs unset.
    monkeypatch.delenv("RAG_DEMO_FAKE", raising=False)
    monkeypatch.delenv("RAG_DEMO_RETRIEVAL", raising=False)
    monkeypatch.delenv("RAG_DEMO_RERANK", raising=False)
    s = Settings()
    assert s.retrieval == "hybrid"
    assert s.top_k == 8
    assert s.rerank_enabled is True

    # Explicit env overrides still win exactly as before.
    monkeypatch.setenv("RAG_DEMO_RETRIEVAL", "dense")
    monkeypatch.setenv("RAG_DEMO_RERANK", "0")
    s = Settings()
    assert s.retrieval == "dense"
    assert s.rerank_enabled is False

    # Fake mode keeps rerank off by default (the CI guarantee).
    monkeypatch.setenv("RAG_DEMO_FAKE", "1")
    monkeypatch.delenv("RAG_DEMO_RERANK", raising=False)
    s = Settings()
    assert s.rerank_enabled is False

    # ...and an explicit RAG_DEMO_RERANK=1 still wins even under fake.
    monkeypatch.setenv("RAG_DEMO_RERANK", "1")
    s = Settings()
    assert s.rerank_enabled is True


# --- Phase 1 (S2): backend timeouts, Ollama retry, queue visibility ---


class _Reply:
    """Minimal stand-in for an LLM reply (only .content is read)."""

    def __init__(self, text):
        self.content = text


class _FlakyLLM:
    """Fails `failures` times with `error`, then answers "ok"."""

    def __init__(self, failures, error):
        self.failures = failures
        self.error = error
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return _Reply("ok")


class _SlowLLM:
    """Never answers within a test timeout: sleeps 0.5s per call."""

    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        import time

        self.calls += 1
        time.sleep(0.5)
        return _Reply("too late")


def _fast_timeout_settings():
    """Settings with instant retries and short deadlines, for tests."""
    from rag_demo.config import Settings

    return Settings(
        llm_timeout_seconds=0.05,
        llm_retry_attempts=3,
        llm_retry_backoff_seconds=(0.0, 0.0),
    )


def test_ollama_transient_error_retried_then_succeeds():
    from rag_demo.ollama_guard import (
        invoke_llm,
        ollama_snapshot,
        reset_ollama_tracker,
    )

    llm = _FlakyLLM(2, ConnectionError("connection refused"))
    reset_ollama_tracker()
    assert invoke_llm(llm, "hi", _fast_timeout_settings(), label="test") == "ok"
    assert llm.calls == 3
    assert ollama_snapshot()["retries_total"] == 2


def test_ollama_http_5xx_is_retried():
    from rag_demo.ollama_guard import invoke_llm

    llm = _FlakyLLM(
        1, RuntimeError("Ollama returned HTTP 503 Service Unavailable")
    )
    assert invoke_llm(llm, "hi", _fast_timeout_settings(), label="test") == "ok"
    assert llm.calls == 2


def test_ollama_http_4xx_is_not_retried():
    from rag_demo.ollama_guard import invoke_llm

    llm = _FlakyLLM(5, RuntimeError("Ollama returned HTTP 400 Bad Request"))
    with pytest.raises(RuntimeError, match="400"):
        invoke_llm(llm, "hi", _fast_timeout_settings(), label="test")
    assert llm.calls == 1


def test_ollama_timeout_is_not_retried():
    from rag_demo.ollama_guard import OllamaTimeoutError, invoke_llm

    llm = _SlowLLM()
    with pytest.raises(OllamaTimeoutError, match="timed out"):
        invoke_llm(llm, "hi", _fast_timeout_settings(), label="test")
    assert llm.calls == 1, "a timeout must never be retried"


def test_ollama_tracker_reports_queue_state():
    from rag_demo.ollama_guard import (
        ollama_snapshot,
        reset_ollama_tracker,
        track_call,
    )

    reset_ollama_tracker()
    with track_call("outer"):
        assert ollama_snapshot()["in_flight"] == 1
        with track_call("inner"):
            snap = ollama_snapshot()
            assert snap["in_flight"] == 2
            assert snap["queued_behind_total"] == 1
    snap = ollama_snapshot()
    assert snap["in_flight"] == 0
    assert snap["calls_total"] == 2
    assert snap["max_in_flight"] == 2


def test_summarize_does_not_retry_timeout():
    """Summarize policy, shared everywhere now: timeouts go straight to
    the raw fallback instead of burning another full timeout on retry."""
    from rag_demo.summarize import _invoke_with_retry

    llm = _SlowLLM()
    text, status = _invoke_with_retry(
        llm, "summarize this", timeout=0.05, attempts=3, backoff=(0.0, 0.0)
    )
    assert text == "" and status == "timeout"
    assert llm.calls == 1


def test_stream_idle_timeout_raises():
    import time

    from rag_demo.ollama_guard import OllamaTimeoutError, iter_with_idle_timeout

    def slow_stream():
        yield "first"
        time.sleep(0.5)
        yield "second"

    with pytest.raises(OllamaTimeoutError, match="stalled"):
        list(iter_with_idle_timeout(slow_stream(), 0.05, label="test-stream"))


def test_timeout_settings_defaults(monkeypatch):
    from rag_demo.config import Settings

    for var in (
        "RAG_DEMO_LLM_TIMEOUT",
        "RAG_DEMO_LLM_RETRY_ATTEMPTS",
        "RAG_DEMO_LLM_RETRY_BACKOFF",
        "RAG_DEMO_CHAT_TIMEOUT",
        "RAG_DEMO_STREAM_IDLE_TIMEOUT",
        "RAG_DEMO_SUMMARY_TIMEOUT",
        "RAG_DEMO_SUMMARY_REQUEST_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.llm_timeout_seconds == 300.0
    assert s.llm_retry_attempts == 3
    assert s.llm_retry_backoff_seconds == (5.0, 15.0)
    assert s.chat_timeout_seconds == 330.0
    assert s.stream_idle_timeout_seconds == 300.0
    assert s.summarize_timeout_seconds == 600.0
    assert s.summarize_request_timeout_seconds == 0.0

    monkeypatch.setenv("RAG_DEMO_LLM_TIMEOUT", "60")
    monkeypatch.setenv("RAG_DEMO_CHAT_TIMEOUT", "90")
    s = Settings()
    assert s.llm_timeout_seconds == 60.0
    assert s.chat_timeout_seconds == 90.0


def test_ask_fails_fast_on_hung_llm(_indexed, monkeypatch):
    """A hung model fails the question in ~0.05s, not after 300s."""
    import dataclasses
    import time

    from langchain_core.runnables import RunnableLambda

    import rag_demo.chain as chain_mod
    from rag_demo.chain import ask
    from rag_demo.ollama_guard import OllamaTimeoutError

    calls = []

    def _slow(prompt):
        calls.append(1)
        time.sleep(0.5)
        return "too late"

    monkeypatch.setattr(
        chain_mod, "get_llm", lambda settings=None: RunnableLambda(_slow)
    )
    settings = dataclasses.replace(
        _indexed,
        llm_timeout_seconds=0.05,
        llm_retry_attempts=1,
        llm_retry_backoff_seconds=(0.0,),
    )
    with pytest.raises(OllamaTimeoutError):
        ask("What is the max parcel weight?", settings)
    assert len(calls) == 1
