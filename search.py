"""index.pt içinde arama: python search.py "soru"  (argümansız çalıştırılırsa soru-cevap döngüsü)."""
import sys

import torch

from build_index import INDEX_PATH

QUERY_PREFIX = "query: "  # parçalar "passage: " ile embed edildi, e5 sorguda bunu bekler
TOP_K = 5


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


def load():
    if not INDEX_PATH.exists():
        sys.exit("index.pt yok, önce build_index.py çalıştır.")
    from sentence_transformers import SentenceTransformer

    index = torch.load(INDEX_PATH, weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(index["model"], device=device)
    return model, index["embeddings"].to(device), index["chunks"]


def search(query: str, model, embeddings: torch.Tensor, chunks: list[dict],
           k: int = TOP_K) -> list[tuple[float, dict]]:
    q = model.encode(query, prompt=QUERY_PREFIX, normalize_embeddings=True, convert_to_tensor=True)
    return top_pages(embeddings @ q, chunks, k)  # vektörler normalize: dot product = cosine


def describe(rank: int, score: float, c: dict) -> str:
    first, last = c["first_page"], c["last_page"]
    pages = str(first) if first == last else f"{first}-{last}"
    return f"{rank}. skor {score:.3f} | {c['pdf']} | sayfa {pages}"


def show(results: list[tuple[float, dict]]) -> None:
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
