"""Cevabı olan ve olmayan soruların birinci sonuç skorlarını karşılaştırır: python calibrate.py"""
import json
import sys

from build_index import ROOT
from evaluate import EVAL_PATH, OWN_PATH, parse_own
from search import load, search

NONE_PATH = ROOT / "eval_none.txt"


def read_questions(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def auc(positive: list[float], negative: list[float]) -> float:
    """Rastgele seçilen bir 'cevabı var' sorusunun skoru, 'cevabı yok' sorusundan yüksek olma olasılığı."""
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def best_threshold(positive: list[float], negative: list[float]) -> tuple[float, float, float]:
    """Dengeli doğruluğu en yüksek eşik: (eşik, cevabı olanların kabul oranı, olmayanların reddi oranı)."""
    best = max(sorted(set(positive + negative)),
               key=lambda t: (sum(p >= t for p in positive) / len(positive)
                              + sum(n < t for n in negative) / len(negative)))
    return (best, sum(p >= best for p in positive) / len(positive),
            sum(n < best for n in negative) / len(negative))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    answerable = [c["q"] for c in json.loads(EVAL_PATH.read_text(encoding="utf-8"))]
    if OWN_PATH.exists():
        answerable += [c["q"] for c in parse_own(OWN_PATH.read_text(encoding="utf-8"))]
    unanswerable = read_questions(NONE_PATH.read_text(encoding="utf-8"))
    model, embeddings, chunks = load()

    def top1(question: str) -> float:
        return search(question, model, embeddings, chunks, k=1)[0][0]

    positive, negative = [top1(q) for q in answerable], [top1(q) for q in unanswerable]
    print("Cevabı OLMAYAN sorular, birinci sonuç skoru (yüksekten düşüğe):")
    for score, q in sorted(zip(negative, unanswerable), reverse=True):
        print(f"  {score:.3f} | {q}")
    print(f"\nCevabı OLAN sorular ({len(positive)}): en düşük {min(positive):.3f}, "
          f"medyan {sorted(positive)[len(positive) // 2]:.3f}, en yüksek {max(positive):.3f}")
    print(f"Cevabı OLMAYAN sorular ({len(negative)}): en düşük {min(negative):.3f}, "
          f"medyan {sorted(negative)[len(negative) // 2]:.3f}, en yüksek {max(negative):.3f}")
    print(f"\nAUC {auc(positive, negative):.2f}  (1.00 = tam ayrışma, 0.50 = ayrışma yok)")
    threshold, accepted, rejected = best_threshold(positive, negative)
    print(f"En iyi eşik {threshold:.3f}: cevabı olanların {accepted:.0%} kabul, olmayanların {rejected:.0%} reddedilir")
    print("\nEşik   | cevabı olanlardan kabul | cevabı olmayanlardan red")
    for t in (0.78, 0.79, 0.80, 0.81, 0.82, 0.83):
        print(f"{t:.2f}   | {sum(p >= t for p in positive) / len(positive):>10.0%}"
              f"             | {sum(n < t for n in negative) / len(negative):>10.0%}")


if __name__ == "__main__":
    main()
