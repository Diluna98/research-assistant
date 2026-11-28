from research_assistant.rag.document_fingerprint import file_sha256


def test_same_file_produces_same_fingerprint(tmp_path):

    paper = tmp_path / "research.pdf"
    paper.write_bytes(b"Research paper contents")

    first = file_sha256(paper)
    second = file_sha256(paper)

    assert first == second
    assert len(first) == 64


def test_changed_contents_produce_different_fingerprint(tmp_path):

    paper = tmp_path / "research.pdf"

    paper.write_bytes(b"AAAA")
    first = file_sha256(paper)

    paper.write_bytes(b"BBBB")
    second = file_sha256(paper)

    assert first != second