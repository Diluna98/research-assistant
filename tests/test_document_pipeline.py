from pathlib import Path

from research_assistant.rag import index_paper, retrieve_semantic

from research_assistant.rag.index_paper import ensure_paper_index
from research_assistant.rag.retrieve_semantic import ensure_document_embeddings


def test_document_change_rebuilds_embeddings(
    tmp_path,
    monkeypatch
):

    pdf_path = tmp_path / "research.pdf"
    chunks_path = tmp_path / "paper_chunks.json"
    cache_path = tmp_path / "paper_embeddings.json"

    pdf_path.write_text("AAAA", encoding="utf-8")

    # Simulate PDF text extraction
    def fake_to_markdown(path, page_chunks):

        assert page_chunks is True

        return [{
            "text": Path(path).read_text(encoding="utf-8")
        }]

    monkeypatch.setattr(
        index_paper.pymupdf4llm,
        "to_markdown",
        fake_to_markdown
    )

    # Simulate embedding generation
    embedding_calls = []

    def fake_embed(texts):

        embedding_calls.append(texts)

        return [
            [float(sum(ord(char) for char in text))]
            for text in texts
        ]

    monkeypatch.setattr(
        retrieve_semantic,
        "embed",
        fake_embed
    )

    # First execution builds both indexes
    assert ensure_paper_index(
        pdf_path,
        chunks_path
    ) is True

    first_embeddings = ensure_document_embeddings(
        chunks_path,
        cache_path
    )

    assert len(embedding_calls) == 1

    # Unchanged document reuses both indexes
    assert ensure_paper_index(
        pdf_path,
        chunks_path
    ) is False

    cached_embeddings = ensure_document_embeddings(
        chunks_path,
        cache_path
    )

    assert cached_embeddings == first_embeddings
    assert len(embedding_calls) == 1

    # Replace the PDF contents
    pdf_path.write_text("BBBB", encoding="utf-8")

    # The document must be indexed again
    assert ensure_paper_index(
        pdf_path,
        chunks_path
    ) is True

    # Embeddings must also be regenerated
    updated_embeddings = ensure_document_embeddings(
        chunks_path,
        cache_path
    )

    assert len(embedding_calls) == 2
    assert updated_embeddings != first_embeddings