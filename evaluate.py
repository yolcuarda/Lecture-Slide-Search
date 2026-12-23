"""eval_set.json ve eval_own.txt sorularıyla aramayı ölçer: python evaluate.py [--holdout]"""
import json
import math
import random
import sys

from build_index import ROOT
from search import load, search

EVAL_PATH = ROOT / "eval_set.json"
OWN_PATH = ROOT / "eval_own.txt"
HOLDOUT_PATH = ROOT / "eval_holdout.txt"  # ayarlamada kullanılmayan bağımsız sorular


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


def per_question(ranks: list[int | None]) -> dict[str, list[float]]:
    """Her soru için üç metriğin değeri; metrik bunların ortalamasıdır."""
    return {
        "hit@1": [float(r == 1) for r in ranks],
        "hit@5": [float(r is not None and r <= 5) for r in ranks],
        "mrr": [1 / r if r else 0.0 for r in ranks],  # doğru sonuç ne kadar üstteyse o kadar yüksek
    }


def summarize(ranks: list[int | None]) -> dict[str, float]:
    return {name: sum(v) / len(v) for name, v in per_question(ranks).items()}


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Evet/hayır oranı (Hit@1, Hit@5) için %95 Wilson aralığı. Bootstrap hepsi doğruyken [1.00–1.00]'a çöker,
    Wilson ise küçük sette ve 0/1 uçlarında da makul aralık verir (24/24 için alt sınır ≈ 0.86)."""
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Yüzdelik (percentile) bootstrap: sorular geri konarak yeniden çekilir, ortalamaların orta %level'i döner.
    O(n_boot · n). Yalnızca soru seçiminin şansını ölçer; soruları yazanın yanlılığını ve ayar yanlılığını düzeltmez."""
    rng = random.Random(seed)  # sabit tohum: aynı veriyle aynı aralık çıksın
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    tail = (1 - level) / 2
    return means[int(tail * n_boot)], means[int((1 - tail) * n_boot) - 1]


def read_cases(holdout: bool) -> list[dict]:
    # grup: temel (ilk set), zor (sonradan yazılan zor sorular), benim (eval_own.txt)
    cases = [{"group": "temel", **c} for c in json.loads(EVAL_PATH.read_text(encoding="utf-8"))]
    if OWN_PATH.exists():
        try:
            cases += [{**c, "group": "benim"} for c in parse_own(OWN_PATH.read_text(encoding="utf-8"))]
        except ValueError as error:
            sys.exit(str(error))
    if holdout:
        # "# --- CEVAPSIZ" satırından sonrası cevapsız sorulardır, burada ölçülmez
        answered = HOLDOUT_PATH.read_text(encoding="utf-8").split("# --- CEVAPSIZ")[0]
        try:
            cases += [{**c, "group": "holdout"} for c in parse_own(answered)]
        except ValueError as error:
            sys.exit(str(error))
    return cases


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")  # hata mesajlarındaki Türkçe karakterler bozulmasın
    cases = read_cases(holdout="--holdout" in sys.argv[1:])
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
        cells = []
        for name, title in (("hit@1", "Hit@1"), ("hit@5", "Hit@5"), ("mrr", "MRR")):
            values = per_question(selected)[name]
            # Hit metrikleri evet/hayır olduğu için Wilson, MRR kesirli olduğu için bootstrap
            low, high = bootstrap_ci(values) if name == "mrr" else wilson_ci(round(sum(values)), len(values))
            cells.append(f"{title} {sum(values) / len(values):.2f} [{low:.2f}–{high:.2f}]")
        print(f"{label}: {len(selected)} soru | " + " | ".join(cells))

    print("\n(köşeli parantez: %95 güven aralığı; Hit: Wilson, MRR: bootstrap)")
    for group in dict.fromkeys(case["group"] for case in cases):  # sıra korunur
        report(group, [r for r, case in zip(ranks, cases) if case["group"] == group])
    report("hepsi (holdout hariç)", [r for r, case in zip(ranks, cases) if case["group"] != "holdout"])  # "benim" grubu asıl güvenilir olanı: slaytlara bakmadan yazılan sorular


if __name__ == "__main__":
    main()
