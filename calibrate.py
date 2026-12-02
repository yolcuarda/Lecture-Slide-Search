"""Cevabı olan ve olmayan soruların birinci sonuç skorlarını dile göre karşılaştırır: python calibrate.py"""
import json
import re
import sys

from build_index import ROOT
from evaluate import EVAL_PATH, OWN_PATH, parse_own
from search import LOW_CONFIDENCE, MIN_SCORE, load, search

NONE_PATH = ROOT / "eval_none.txt"
# Yalnızca raporu dile göre ayırmak için (aramada dil tespiti yok): Türkçe harf yoksa ve bu kelimelerden biri varsa İngilizce
ENGLISH_WORDS = {"the", "what", "how", "does", "is", "are", "why", "which", "when", "between", "of", "and",
                 "can", "with", "from", "difference", "explain", "who", "where"}


def is_english(query: str) -> bool:
    if re.search("[çğıöşüÇĞİÖŞÜ]", query):
        return False
    return any(w in ENGLISH_WORDS for w in re.findall(r"[a-z']+", query.lower()))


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


def report(label: str, positive: list[float], negative: list[float]) -> None:
    print(f"\n===== {label}: cevaplı {len(positive)}, cevapsız {len(negative)} =====")
    if not positive or not negative:
        print("  (karşılaştırma için her iki gruptan da soru gerekli)")
        return
    print(f"cevaplı  skor: en düşük {min(positive):.3f}, medyan {sorted(positive)[len(positive) // 2]:.3f}, "
          f"en yüksek {max(positive):.3f}")
    print(f"cevapsız skor: en düşük {min(negative):.3f}, medyan {sorted(negative)[len(negative) // 2]:.3f}, "
          f"en yüksek {max(negative):.3f}")
    print(f"AUC {auc(positive, negative):.2f}  (1.00 = tam ayrışma, 0.50 = ayrışma yok)")
    threshold, accepted, rejected = best_threshold(positive, negative)
    print(f"En iyi eşik {threshold:.3f}: cevaplıların {accepted:.0%} kabul, cevapsızların {rejected:.0%} reddedilir")
    print(f"Uygulanan eşikler (gizle {MIN_SCORE:.2f}, uyar {LOW_CONFIDENCE:.2f}):")
    for name, t in (("gizle", MIN_SCORE), ("uyar ", LOW_CONFIDENCE)):
        print(f"  {name} {t:.2f}: cevaplılardan {sum(p < t for p in positive)}/{len(positive)} etkilenir, "
              f"cevapsızlardan {sum(n < t for n in negative)}/{len(negative)} yakalanır")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    answerable = [c["q"] for c in json.loads(EVAL_PATH.read_text(encoding="utf-8"))]
    if OWN_PATH.exists():
        answerable += [c["q"] for c in parse_own(OWN_PATH.read_text(encoding="utf-8"))]
    unanswerable = read_questions(NONE_PATH.read_text(encoding="utf-8"))
    model, embeddings, chunks = load()

    def top1(question: str) -> float:
        return search(question, model, embeddings, chunks, k=1)[0][0]

    for name, pick in (("Türkçe sorular", lambda q: not is_english(q)), ("İngilizce sorular", is_english)):
        positive = [top1(q) for q in answerable if pick(q)]
        negative = [top1(q) for q in unanswerable if pick(q)]
        report(name, positive, negative)


if __name__ == "__main__":
    main()
