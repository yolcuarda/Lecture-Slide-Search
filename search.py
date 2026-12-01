"""index.pt içinde arama: python search.py "soru"  (argümansız çalıştırılırsa soru-cevap döngüsü)."""
import sys

import torch

from build_index import INDEX_PATH, MODEL_NAME

QUERY_PREFIX = "query: "  # parçalar "passage: " ile embed edildi, e5 sorguda bunu bekler
TOP_K = 5
# Birinci sonucun skoru bunun altındaysa "cevap slaytlarda olmayabilir" uyarısı verilir.
# shortcut: eşik 43 cevaplı ve 22 cevapsız soruyla (calibrate.py) seçildi; sonuçları gizlemez,
# yalnızca uyarır. PDF'ler veya model değişirse calibrate.py ile yeniden ayarla.
LOW_CONFIDENCE = 0.82
# Skoru bunun altındaki sonuçlar kullanıcıya gösterilmez (evaluate.py ve calibrate.py etkilenmez, ham sonucu kullanır).
# shortcut: calibrate.py/ölçüm: 0.80'de 30 doğru sonuçtan 1'i kayboldu, cevapsız soruların %36'sında liste boşaldı.
# İngilizce sorular daha düşük skor aldığı için bunlardan bazı doğru sonuçlar da gizlenebilir.
MIN_SCORE = 0.80


def visible(results: list[tuple[float, dict]]) -> list[tuple[float, dict]]:
    return [r for r in results if r[0] >= MIN_SCORE]


def is_low_confidence(results: list[tuple[float, dict]]) -> bool:
    return bool(results) and results[0][0] < LOW_CONFIDENCE


def top_pages(scores: torch.Tensor, chunks: list[dict], k: int = TOP_K) -> list[tuple[float, dict]]:
    """En yüksek skorlu k sonuç; bölünmüş bir sayfa yalnızca en iyi yarısıyla görünür. O(N log N)."""
    results, seen = [], set()
    for i in scores.argsort(descending=True).tolist():
        c = chunks[i]
        key = (c["pdf"], c["first_page"], c["last_page"])
        if key in seen:
            continue
        seen.add(key)
        results.append((scores[i].item(), c))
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
    return top_pages(embeddings @ q, chunks, k)  # vektörler normalize: dot product = cosine


def describe(rank: int, score: float, c: dict, score_word: str = "skor", page_word: str = "sayfa") -> str:
    first, last = c["first_page"], c["last_page"]
    pages = str(first) if first == last else f"{first}-{last}"
    return f"{rank}. {score_word} {score:.3f} | {c['pdf']} | {page_word} {pages}"


def show(results: list[tuple[float, dict]]) -> None:
    if results and not visible(results):
        print(f"\nSlaytlarda ilgili bir sonuç bulunamadı (en iyi skor {results[0][0]:.3f}, "
              f"gösterim eşiği {MIN_SCORE}).")
        return
    results = visible(results)
    if is_low_confidence(results):
        print(f"\nUyarı: en iyi skor {results[0][0]:.3f} < {LOW_CONFIDENCE}; "
              "bu sorunun cevabı slaytlarda olmayabilir. Sonuçlar yine de aşağıda.")
    for rank, (score, c) in enumerate(results, start=1):
        print(f"\n{describe(rank, score, c)}")
        print(f"   {c['text'][:250]}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model, embeddings, chunks = load()
    if len(sys.argv) > 1:
        show(search(" ".join(sys.argv[1:]), model, embeddings, chunks))
        return
    while True:
        try:
            query = input("\nSoru (çıkmak için boş bırak): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        show(search(query, model, embeddings, chunks))


if __name__ == "__main__":
    main()
