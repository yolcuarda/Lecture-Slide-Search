"""pdfs/ klasöründeki PDF'leri parçalar, embedding'ler ve index.pt olarak kaydeder."""
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).parent
PDF_DIR = ROOT / "pdfs"
INDEX_PATH = ROOT / "index.pt"
MODEL_NAME = "intfloat/multilingual-e5-base"  # slaytlar Türkçe
PASSAGE_PREFIX = "passage: "  # e5 bunu bekler; sorgu tarafında "query: " kullanılmalı
MIN_WORDS = 50  # bundan kısa parça komşu sayfayla birleşir
BATCH_SIZE = 32
# İşletim Sistemleri slaytlarının alt yazısı (hemen üstündeki "1.28" gibi slayt numarasıyla birlikte)
FOOTER = re.compile(
    r"(?:^\d+\.\d+\s+)?^Silberschatz, Galvin and Gagne ©2009\s+"
    r"^Operating System Concepts with Java – 8th Edition",
    re.MULTILINE,
)


def clean_text(raw: str) -> str:
    return " ".join(FOOTER.sub("", raw).split())


def read_pages(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        return [clean_text(page.get_text()) for page in doc]


def chunk_pages(pages: list[str], pdf_name: str, min_words: int = MIN_WORDS) -> list[dict]:
    """Sayfa başına bir parça; kısa sayfalar min_words dolana kadar sonrakilerle birleşir. O(N)."""
    chunks = []
    texts, first, words = [], 0, 0
    for number, text in enumerate(pages, start=1):  # PDF'in fiziksel sayfa numarası
        if not text:
            continue
        if not texts:
            first = number
        texts.append(text)
        last = number
        words += len(text.split())
        if words >= min_words:
            chunks.append({"pdf": pdf_name, "first_page": first, "last_page": last, "text": " ".join(texts)})
            texts, words = [], 0
    if texts:  # sonda kalan kısa kuyruk önceki parçaya eklenir
        if chunks:
            chunks[-1]["text"] += " " + " ".join(texts)
            chunks[-1]["last_page"] = last
        else:
            chunks.append({"pdf": pdf_name, "first_page": first, "last_page": last, "text": " ".join(texts)})
    return chunks


def split_long(chunk: dict, count_tokens, max_tokens: int) -> list[dict]:
    """Sınırı aşan parçayı kelime ortasından ikiye böler (gerekirse tekrar); sayfa bilgisi aynı kalır."""
    words = chunk["text"].split()
    if len(words) < 2 or count_tokens(chunk["text"]) <= max_tokens:
        return [chunk]
    mid = len(words) // 2
    return [piece for half in (words[:mid], words[mid:])
            for piece in split_long({**chunk, "text": " ".join(half)}, count_tokens, max_tokens)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pdf_paths = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_paths:
        sys.exit(f"PDF bulunamadı: {PDF_DIR}")

    chunks = []
    for path in pdf_paths:
        pages = read_pages(path)
        pdf_chunks = chunk_pages(pages, path.name)
        empty = sum(not p for p in pages)
        print(f"{path.name}: {len(pages)} sayfa, {empty} metinsiz sayfa, {len(pdf_chunks)} parça")
        chunks.extend(pdf_chunks)
    if not chunks:
        sys.exit("Hiç metin çıkmadı (taranmış/görsel PDF olabilir, OCR yok).")

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    limit = model.max_seq_length  # aşan kısmı model sessizce keser

    def count_tokens(text: str) -> int:
        return len(model.tokenizer(PASSAGE_PREFIX + text, verbose=False)["input_ids"])

    too_long = sum(count_tokens(c["text"]) > limit for c in chunks)
    print(f"{too_long}/{len(chunks)} parça {limit} token'dan uzun, bölünüyor")
    chunks = [piece for c in chunks for piece in split_long(c, count_tokens, limit)]
    assert all(count_tokens(c["text"]) <= limit for c in chunks)
    texts = [c["text"] for c in chunks]

    embeddings = model.encode(texts, prompt=PASSAGE_PREFIX, batch_size=BATCH_SIZE,
                              normalize_embeddings=True,  # dot product = cosine similarity
                              convert_to_tensor=True, show_progress_bar=True)
    torch.save({"model": MODEL_NAME, "chunks": chunks, "embeddings": embeddings.cpu()}, INDEX_PATH)
    print(f"Kaydedildi: {INDEX_PATH.name} | {len(chunks)} parça, {tuple(embeddings.shape)}, device={device}")


if __name__ == "__main__":
    main()
