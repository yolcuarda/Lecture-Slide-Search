"""eval_set.json ve eval_own.txt sorularıyla aramayı ölçer: python evaluate.py"""
import json
import sys

from build_index import ROOT
from search import load, search

EVAL_PATH = ROOT / "eval_set.json"
OWN_PATH = ROOT / "eval_own.txt"


def parse_pages(text: str) -> list[int]:
    """"4, 6-8" -> [4, 6, 7, 8]"""
    pages = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        pages.extend(range(int(first), int(last or first) + 1))
    return pages


def parse_own(text: str) -> list[dict]:
    """eval_own.txt satırları: 'Soru | PDF adı: sayfalar ; PDF adı: sayfalar'."""
    cases = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            question, _, answer_part = line.rpartition("|")  # soruda "|" geçebilir
            answers = {}
            for item in answer_part.split(";"):
                pdf, _, pages = item.partition(":")
                answers[pdf.strip()] = parse_pages(pages)
            if not question.strip() or not all(answers):
                raise ValueError
        except ValueError:
            raise ValueError(f"eval_own.txt satır {number}: biçim 'Soru | PDF adı: sayfalar' olmalı: {line}") from None
        cases.append({"q": question.strip(), "answers": answers})
    return cases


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
    sys.stderr.reconfigure(encoding="utf-8")  # hata mesajlarındaki Türkçe karakterler bozulmasın
    # grup: temel (ilk set), zor (sonradan yazılan zor sorular), benim (eval_own.txt)
    cases = [{"group": "temel", **c} for c in json.loads(EVAL_PATH.read_text(encoding="utf-8"))]
    if OWN_PATH.exists():
        try:
            cases += [{**c, "group": "benim"} for c in parse_own(OWN_PATH.read_text(encoding="utf-8"))]
        except ValueError as error:
            sys.exit(str(error))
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
        print(f"{status} sıra {rank!s:>4} | [{case['group']}] {case['q']}")

    def report(label: str, selected: list[int | None]) -> None:
        m = summarize(selected)
        print(f"{label}: {len(selected)} soru | Hit@1 {m['hit@1']:.2f} | Hit@5 {m['hit@5']:.2f} | MRR {m['mrr']:.2f}")

    print()
    for group in dict.fromkeys(case["group"] for case in cases):  # sıra korunur
        report(group, [r for r, case in zip(ranks, cases) if case["group"] == group])
    report("hepsi", ranks)  # "benim" grubu asıl güvenilir olanı: slaytlara bakmadan yazılan sorular


if __name__ == "__main__":
    main()
