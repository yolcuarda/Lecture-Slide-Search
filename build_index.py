"""pdfs/ klasöründeki PDF'leri parçalar, embedding'ler ve index.pt olarak kaydeder."""
import re
import shutil
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).parent
PDF_DIR = ROOT / "pdfs"
INDEX_PATH = ROOT / "index.pt"
MODEL_NAME = "intfloat/multilingual-e5-base"  # slaytlar Türkçe
PASSAGE_PREFIX = "passage: "  # e5 bunu bekler; sorgu tarafında "query: " kullanılmalı
MIN_WORDS = 30  # bundan kısa parça komşu sayfayla birleşir (0/20/30/50/80/120 denendi; 80+ büyük parçalarla sahte kazanç veriyor)
BATCH_SIZE = 32
# İşletim Sistemleri slaytlarının alt yazısı (hemen üstündeki "1.28" gibi slayt numarasıyla birlikte)
FOOTER = re.compile(
    r"(?:^\d+\.\d+\s+)?^Silberschatz, Galvin and Gagne ©2009\s+"
    r"^Operating System Concepts with Java – 8th Edition",
    re.MULTILINE,
)


# Sembol fontları (Wingdings, Webdings, Symbol) metne özel kod olarak çıkıyor; bu slaytlardaki karşılıkları
BULLETS = {0xF06E: "•", 0xF0B7: "•", 0xF076: "•", 0xF097: "•", 0xF06C: "◦", 0xF034: "▸"}
SYMBOLS = {0xF05B: "→", 0xF0AE: "→", 0xF0DE: "⇒", 0xF0BA: "≡", 0xF0B9: "≠", 0xF0A3: "≤", 0xF061: "α",
           0xF074: "τ", 0xF03D: "=", 0xF02B: "+", 0xF02D: "−", 0xF028: "(", 0xF029: ")", 0xF04A: "☺"}
# Arama için maddeler silinir, matematik sembolleri kalır; ekranda (app.py) maddeler gösterilir
EMBED_SYMBOLS = {**dict.fromkeys(BULLETS), **SYMBOLS}
PRIVATE_USE = re.compile("[-]")  # çevrilmeyen kalan sembol kodları
# Her sayfada tekrar eden ve anlam taşımayan slayt işaretleri (Ağlar notları)
NOISE = re.compile(r"Bölüm\s+\d+\s*–\s*Taşıma Katmanı|\bSlayt\s*(?:–\s*)?\d+\b|Introduction:\s*1-\d+")


def clean_text(raw: str) -> str:
    """Arama için metin: alt yazı, slayt işaretleri ve sembol kodları temizlenir, boşluklar tek olur."""
    text = NOISE.sub("", FOOTER.sub("", raw)).translate(EMBED_SYMBOLS)
    return " ".join(PRIVATE_USE.sub("", text).split())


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


def embed_chunks(chunks: list[dict], model, show_progress: bool = False):
    """Uzun parçaları böler ve embed eder; (parçalar, CPU tensor) döndürür."""
    limit = model.max_seq_length  # aşan kısmı model sessizce keser

    def count_tokens(text: str) -> int:
        return len(model.tokenizer(PASSAGE_PREFIX + text, verbose=False)["input_ids"])

    chunks = [piece for c in chunks for piece in split_long(c, count_tokens, limit)]
    assert all(count_tokens(c["text"]) <= limit for c in chunks)
    embeddings = model.encode([c["text"] for c in chunks], prompt=PASSAGE_PREFIX, batch_size=BATCH_SIZE,
                              normalize_embeddings=True,  # dot product = cosine similarity
                              convert_to_tensor=True, show_progress_bar=show_progress)
    return chunks, embeddings.cpu()


def save_index(chunks: list[dict], embeddings, model_name: str, index_path: Path = INDEX_PATH) -> None:
    import torch

    tmp = index_path.with_suffix(".tmp.pt")
    torch.save({"model": model_name, "chunks": chunks, "embeddings": embeddings.cpu()}, tmp)
    tmp.replace(index_path)  # yazma yarıda kalırsa eski index bozulmaz


def add_pdf(src: Path, model, model_name: str, embeddings, chunks: list[dict],
            pdf_dir: Path = PDF_DIR, index_path: Path = INDEX_PATH):
    """Tek PDF'i kütüphaneye ekler, yalnızca onu embed eder. (embeddings, chunks, (durum, ayrıntı)) döndürür."""
    import torch

    name, dest = src.name, pdf_dir / src.name

    def unchanged(status: str, detail=None):
        return embeddings, chunks, (status, detail)

    if dest.exists() and dest.read_bytes() != src.read_bytes():
        return unchanged("name_conflict")
    if dest.exists() and any(c["pdf"] == name for c in chunks):
        return unchanged("exists")
    try:
        new_chunks = chunk_pages(read_pages(src), name)
    except Exception as error:  # bozuk veya şifreli dosya
        return unchanged("unreadable", type(error).__name__)
    if not new_chunks:
        return unchanged("no_text")

    new_chunks, new_embeddings = embed_chunks(new_chunks, model)
    keep = [i for i, c in enumerate(chunks) if c["pdf"] != name]
    if keep:
        new_embeddings = torch.cat([embeddings[keep].cpu(), new_embeddings])
    all_chunks = [chunks[i] for i in keep] + new_chunks
    pdf_dir.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copyfile(src, dest)
    save_index(all_chunks, new_embeddings, model_name, index_path)
    return new_embeddings, all_chunks, ("added", len(new_chunks))


def remove_pdf(name: str, embeddings, chunks: list[dict], model_name: str,
               pdf_dir: Path = PDF_DIR, index_path: Path = INDEX_PATH):
    """PDF'i index'ten çıkarır; dosyayı silmez, pdfs/removed/ altına taşır. (embeddings, chunks, yeni yol)."""
    keep = [i for i, c in enumerate(chunks) if c["pdf"] != name]
    if len(keep) == len(chunks):
        return embeddings, chunks, None

    new_chunks = [chunks[i] for i in keep]
    new_embeddings = embeddings[keep] if keep else None
    # önce index: taşıma başarısız olursa dosya yerinde kalır ve tekrar eklenebilir
    if keep:
        save_index(new_chunks, new_embeddings, model_name, index_path)
    else:
        index_path.unlink(missing_ok=True)

    source, target = pdf_dir / name, None
    if source.exists():
        removed = pdf_dir / "removed"  # alt klasör olduğu için build_index.py taramaz
        removed.mkdir(exist_ok=True)
        target, n = removed / name, 2
        while target.exists():  # daha önce kaldırılan dosyanın üzerine yazma
            target, n = removed / f"{source.stem} ({n}){source.suffix}", n + 1
        source.rename(target)
    return new_embeddings, new_chunks, target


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
    before = len(chunks)
    chunks, embeddings = embed_chunks(chunks, model, show_progress=True)
    print(f"Uzun parçalar bölündü: {before} -> {len(chunks)}")
    save_index(chunks, embeddings, MODEL_NAME, INDEX_PATH)
    print(f"Kaydedildi: {INDEX_PATH.name} | {len(chunks)} parça, {tuple(embeddings.shape)}, device={device}")


if __name__ == "__main__":
    main()
