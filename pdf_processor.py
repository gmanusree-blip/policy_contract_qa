
import pymupdf
from transformers import AutoTokenizer


# Tokenizer used to divide PDF text into chunks
TOKENIZER_NAME = "intfloat/e5-base-v2"


# STEP 1: Extract text from PDF
def extract_pages(pdf_bytes):

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    document.close()

    return pages


# STEP 2: Divide text into chunks
def chunk_pages(pages, chunk_size=450, overlap=50):

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME
    )

    chunks = []

    for page in pages:

        text = page["text"]

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        start = 0

        while start < len(token_ids):

            end = min(start + chunk_size, len(token_ids))

            chunk_text = tokenizer.decode(
                token_ids[start:end],
                skip_special_tokens=True
            ).strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": len(chunks),
                    "page": page["page"],
                    "text": chunk_text
                })

            if end == len(token_ids):
                break

            start = end - overlap

    return chunks


# STEP 3: Process the complete PDF
def process_pdf(pdf_bytes):

    pages = extract_pages(pdf_bytes)

    chunks = chunk_pages(pages)

    return chunks
