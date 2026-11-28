import json
from pathlib import Path
import pymupdf4llm
from research_assistant.rag.document_fingerprint import file_sha256

def find_paper(papers_dir="papers"):

    directory = Path(papers_dir)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Paper directory not found: {directory}"
        )

    pdf_files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF documents found in the papers directory"
        )

    if len(pdf_files) > 1:
        raise ValueError(
            "Multiple PDFs found. Specify which paper to index."
        )

    return pdf_files[0]


def index_paper(
    pdf_path=None,
    output_path="results/paper_chunks.json"
):

    if pdf_path is None:
        pdf_path = find_paper()
    else:
        pdf_path = Path(pdf_path)

    output_path = Path(output_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Research paper not found: {pdf_path}"
        )

    chunks = []
    chunk_id = 0

    pages = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True
    )

    chunk_size = 180
    overlap = 30
    step = chunk_size - overlap

    for page_number, page in enumerate(pages, start=1):

        words = page["text"].split()

        for start in range(0, len(words), step):

            chunk_words = words[start:start + chunk_size]

            if not chunk_words:
                continue

            chunks.append({
                "chunk_id": chunk_id,
                "page": page_number,
                "text": " ".join(chunk_words)
            })

            chunk_id += 1

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            chunks,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    metadata = {
        "pdf_filename": pdf_path.name,
        "pdf_sha256": file_sha256(pdf_path),
        "chunks_sha256": file_sha256(output_path)
    }

    metadata_path = output_path.with_name(
        "paper_index_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    return chunks

def ensure_paper_index(
    pdf_path=None,
    output_path="results/paper_chunks.json"
):

    if pdf_path is None:
        pdf_path = find_paper()
    else:
        pdf_path = Path(pdf_path)

    output_path = Path(output_path)

    metadata_path = output_path.with_name(
        "paper_index_metadata.json"
    )

    if output_path.is_file() and metadata_path.is_file():

        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

        except (OSError, UnicodeError, json.JSONDecodeError):
            metadata = {}

        if isinstance(metadata, dict):

            valid_index = (
                metadata.get("pdf_filename") == pdf_path.name
                and metadata.get("pdf_sha256") == file_sha256(pdf_path)
                and metadata.get("chunks_sha256")
                == file_sha256(output_path)
            )

            if valid_index:
                print("Existing document index is valid.")
                return False

    print("Document index missing or outdated. Rebuilding...")

    index_paper(
        pdf_path=pdf_path,
        output_path=output_path
    )

    return True


if __name__ == "__main__":

    chunks = index_paper()

    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks[:3]:

        print(f"\nChunk {chunk['chunk_id']}")
        print(f"Page: {chunk['page']}")
        print(f"Text: {chunk['text'][:200]}...")