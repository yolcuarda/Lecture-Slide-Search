"""eval_set.json sorularıyla aramayı ölçer: python evaluate.py"""
import json
import sys

from build_index import ROOT
from search import load, search

EVAL_PATH = ROOT / "eval_set.json"


def is_hit(chunk: dict, answers: dict[str, list[int]]) -> bool:
    """Parçanın sayfa aralığı beklenen sayfalardan birini içeriyor mu?"""
    return any(chunk["first_page"] <= p <= chunk["last_page"] for p in answers.get(chunk["pdf"], []))


def first_hit_rank(results: list[tuple[float, dict]], answers: dict[str, list[int]]) -> int | None:
    return next((rank for rank, (_, c) in enumerate(results, start=1) if is_hit(c, answers)), None)


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,  # doğru sonuç ne kadar üstteyse o kadar yüksek
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    model, embeddings, chunks = load()

    # yanlış yazılmış PDF adı veya sayfa, sessizce "bulunamadı" sayılmasın
    for case in cases:
        for pdf, pages in case["answers"].items():
            for p in pages:
                if not any(is_hit(c, {pdf: [p]}) for c in chunks):
                    sys.exit(f"Index'te yok: {pdf} sayfa {p} ({case['q']})")

    ranks = []
    for case in cases:
        results = search(case["q"], model, embeddings, chunks, k=len(chunks))
        rank = first_hit_rank(results, case["answers"])
        ranks.append(rank)
        status = "OK " if rank and rank <= 5 else "KAÇ"
        print(f"{status} sıra {rank!s:>4} | {case['q']}")

    m = summarize(ranks)
    print(f"\n{len(cases)} soru | Hit@1 {m['hit@1']:.2f} | Hit@5 {m['hit@5']:.2f} | MRR {m['mrr']:.2f}")


if __name__ == "__main__":
    main()
