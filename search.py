"""index.pt içinde arama: python search.py "soru"  (argümansız çalıştırılırsa soru-cevap döngüsü)."""
import math
import re
import sys
from collections import Counter

import torch

from build_index import INDEX_PATH, MODEL_NAME

QUERY_PREFIX = "query: "  # parçalar "passage: " ile embed edildi, e5 sorguda bunu bekler
TOP_K = 5
# Sıralama: (1 - w) anlam benzerliği + w kelime eşleşmesi (BM25). Ekranda yine anlam skoru gösterilir,
# eşikler bu skora göre. shortcut: w = 0.35 aynı 43 soruda 7 varyant denenip seçildi, kesin değer değil
# (0.20–0.50 arası benzer, hepsi Hit@5'i artırdı). Soru seti büyürse yeniden dene.
HYBRID_WEIGHT = 0.35
STEM_LENGTH = 5  # Türkçe ekler için kaba kök: kelimenin ilk 5 harfi (basit ve ölçümde işe yaradı)
# Birinci sonucun skoru bunun altındaysa "cevap slaytlarda olmayabilir" uyarısı verilir.
# shortcut: eşik 43 cevaplı ve 22 cevapsız soruyla (calibrate.py) seçildi; sonuçları gizlemez,
# yalnızca uyarır. PDF'ler veya model değişirse calibrate.py ile yeniden ayarla.
LOW_CONFIDENCE = 0.82
# Skoru bunun altındaki sonuçlar kullanıcıya gösterilmez (evaluate.py ve calibrate.py etkilenmez, ham sonucu kullanır).
# shortcut: ölçüm: 0.80'de 36 doğru sonuçtan 2'si kayboldu, cevapsız soruların %41'inde liste boşaldı.
MIN_SCORE = 0.80
# İngilizce sorular aynı Türkçe slaytlara ortalama 0.06 düşük skor alır (24 çeviri çiftiyle ölçüldü) ve
# cevaplı/cevapsız skorları daha iç içedir. İngilizce soruda her iki eşik bu kadar aşağı kayar.
# shortcut: 0.04, 24 cevaplı + 12 cevapsız İngilizce soruyla seçildi (calibrate.py); dil tespiti kaba bir
# kelime listesi, diğer diller Türkçe sayılır. Başka dil desteklenecekse dil başına ayrı ölçüm gerekir.
ENGLISH_OFFSET = 0.04
ENGLISH_WORDS = {"the", "what", "how", "does", "is", "are", "why", "which", "when", "between", "of", "and",
                 "can", "with", "from", "difference", "explain", "who", "where"}


def is_english(query: str) -> bool:
    if re.search("[çğıöşüÇĞİÖŞÜ]", query):  # Türkçe'ye özgü harf
        return False
    return any(w in ENGLISH_WORDS for w in re.findall(r"[a-z']+", query.lower()))


def score_offset(query: str) -> float:
    return ENGLISH_OFFSET if is_english(query) else 0.0


def visible(results: list[tuple[float, dict]], offset: float = 0.0) -> list[tuple[float, dict]]:
    return [r for r in results if r[0] >= MIN_SCORE - offset]


def is_low_confidence(results: list[tuple[float, dict]], offset: float = 0.0) -> bool:
    return bool(results) and results[0][0] < LOW_CONFIDENCE - offset


def tokenize(text: str) -> list[str]:
    text = text.replace("İ", "i").replace("I", "ı").lower()  # Python'un lower()'ı Türkçe İ/I'yı bilmez
    return [t[:STEM_LENGTH] for t in re.findall(r"\w+", text)]


def bm25_scores(query: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> torch.Tensor:
    """Sorudaki kelimelerin parçalarda geçmesine göre BM25 skoru. Her aramada yeniden hesaplanır."""
    # shortcut: 500 parçada milisaniyeler sürer; kütüphane on binlerce parçaya çıkarsa önbelleğe al
    docs = [Counter(tokenize(c["text"])) for c in chunks]
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / len(docs)
    scores = torch.zeros(len(docs))
    for term in set(tokenize(query)):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            if term in d:
                scores[i] += idf * d[term] * (k1 + 1) / (d[term] + k1 * (1 - b + b * lengths[i] / average))
    return scores


def minmax(x: torch.Tensor) -> torch.Tensor:
    low, high = x.min(), x.max()
    return (x - low) / (high - low) if high > low else torch.zeros_like(x)


def top_pages(scores: torch.Tensor, chunks: list[dict], k: int = TOP_K,
              shown: torch.Tensor | None = None) -> list[tuple[float, dict]]:
    """scores'a göre en iyi k sonuç; bölünmüş bir sayfa yalnızca en iyi yarısıyla görünür. O(N log N).
    shown verilirse sonuçta bu skorlar görünür (sıralama scores'a göre)."""
    shown = scores if shown is None else shown
    results, seen = [], set()
    for i in scores.argsort(descending=True).tolist():
        c = chunks[i]
        key = (c["pdf"], c["first_page"], c["last_page"])
        if key in seen:
            continue
        seen.add(key)
        results.append((shown[i].item(), c))
        if len(results) == k:
            break
    return results


def load(allow_empty: bool = False):
    """(model, embeddings, chunks). allow_empty: index yoksa boş kütüphaneyle başla (arayüz için)."""
    if not INDEX_PATH.exists() and not allow_empty:
        sys.exit("index.pt yok, önce build_index.py çalıştır.")
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not INDEX_PATH.exists():
        return SentenceTransformer(MODEL_NAME, device=device), None, []
    index = torch.load(INDEX_PATH, weights_only=True)
    model = SentenceTransformer(index["model"], device=device)
    return model, index["embeddings"].to(device), index["chunks"]


def search(query: str, model, embeddings: torch.Tensor, chunks: list[dict],
           k: int = TOP_K) -> list[tuple[float, dict]]:
    q = model.encode(query, prompt=QUERY_PREFIX, normalize_embeddings=True, convert_to_tensor=True)
    dense = embeddings @ q  # vektörler normalize: dot product = cosine
    lexical = bm25_scores(query, chunks).to(dense.device)
    mixed = (1 - HYBRID_WEIGHT) * minmax(dense) + HYBRID_WEIGHT * minmax(lexical)
    return top_pages(mixed, chunks, k, shown=dense)


def describe(rank: int, score: float, c: dict, score_word: str = "skor", page_word: str = "sayfa") -> str:
    first, last = c["first_page"], c["last_page"]
    pages = str(first) if first == last else f"{first}-{last}"
    return f"{rank}. {score_word} {score:.3f} | {c['pdf']} | {page_word} {pages}"


def show(results: list[tuple[float, dict]], offset: float = 0.0) -> None:
    if results and not visible(results, offset):
        print(f"\nSlaytlarda ilgili bir sonuç bulunamadı (en iyi skor {results[0][0]:.3f}, "
              f"gösterim eşiği {MIN_SCORE - offset:.2f}).")
        return
    results = visible(results, offset)
    if is_low_confidence(results, offset):
        print(f"\nUyarı: en iyi skor {results[0][0]:.3f} < {LOW_CONFIDENCE - offset:.2f}; "
              "bu sorunun cevabı slaytlarda olmayabilir. Sonuçlar yine de aşağıda.")
    for rank, (score, c) in enumerate(results, start=1):
        print(f"\n{describe(rank, score, c)}")
        print(f"   {c['text'][:250]}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model, embeddings, chunks = load()
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show(search(query, model, embeddings, chunks), score_offset(query))
        return
    while True:
        try:
            query = input("\nSoru (çıkmak için boş bırak): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        show(search(query, model, embeddings, chunks), score_offset(query))


if __name__ == "__main__":
    main()
