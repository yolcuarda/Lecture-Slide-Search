"""index.pt içinde arama: python search.py "soru"  (argümansız çalıştırılırsa soru-cevap döngüsü)."""
import math
import re
import sys
from collections import Counter

import torch

from build_index import INDEX_PATH, MODEL_NAME

QUERY_PREFIX = "query: "  # parçalar "passage: " ile embed edildi, e5 sorguda bunu bekler
TOP_K = 5
# Aday üretme: (1 - w) anlam benzerliği + w kelime eşleşmesi (BM25). shortcut: w = 0.35 aynı sorularda
# 7 varyant denenip seçildi, kesin değer değil (0.20–0.50 arası benzer). Soru seti büyürse yeniden dene.
HYBRID_WEIGHT = 0.35
STEM_LENGTH = 5  # Türkçe ekler için kaba kök: kelimenin ilk 5 harfi (basit ve ölçümde işe yaradı)
# Son sıralama: ilk RERANK_CANDIDATES aday, soruyla birlikte okuyan bir reranker (cross-encoder) ile yeniden
# sıralanır. Ekranda ve eşiklerde onun skoru (0–1 arası olasılık) kullanılır; dilden bağımsız çalışır.
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # ~2.3 GB, ilk kullanımda Hugging Face'ten iner
# shortcut: 20/30/50/80/120 denendi: 30'da +1 soru, 50–120'de ek kazanç yok (daha çok rakip, bazı sorular kötüleşiyor)
RERANK_CANDIDATES = 30
# Birinci sonucun skoru bunun altındaysa "cevap slaytlarda olmayabilir" uyarısı verilir.
# shortcut: eşik 67 cevaplı ve 32 cevapsız soruyla (calibrate.py) seçildi; sonuçları gizlemez, yalnızca uyarır.
# PDF'ler veya model değişirse calibrate.py ile yeniden kontrol et.
LOW_CONFIDENCE = 0.08
# Skoru bunun altındaki sonuçlar kullanıcıya gösterilmez (evaluate.py ve calibrate.py etkilenmez, ham sonucu kullanır).
MIN_SCORE = 0.02
_reranker = None


def visible(results: list[tuple[float, dict]]) -> list[tuple[float, dict]]:
    return [r for r in results if r[0] >= MIN_SCORE]


DISPLAY_POOL = 15  # kopyalar elenince TOP_K sonuç kalsın diye ekranda bundan fazla aday çekilir
DUPLICATE_OVERLAP = 0.9  # küçük parçanın kelimelerinin bu oranı başka PDF'teki sonuçta varsa kopya sayılır


def unique(results: list[tuple[float, dict]], k: int = TOP_K) -> list[tuple[float, dict]]:
    """Başka bir PDF'teki aynı slaytı (ders6/ders7) eler, skoru yüksek olan kalır; ilk k sonucu döndürür.
    Yalnızca gösterim içindir: evaluate.py ve calibrate.py ham sonucu kullanır.
    shortcut: kelime kümesi örtüşmesi, O(k² · kelime); biçimi farklı aynı slayt kopya sayılmayabilir."""
    kept, sets = [], []
    for score, c in results:
        words = set(tokenize(c["text"]))
        if not any(c["pdf"] != other["pdf"] and min(len(words), len(w)) >= 8
                   and len(words & w) / min(len(words), len(w)) >= DUPLICATE_OVERLAP
                   for (_, other), w in zip(kept, sets)):
            kept.append((score, c))
            sets.append(words)
    return kept[:k]


def is_low_confidence(results: list[tuple[float, dict]]) -> bool:
    return bool(results) and results[0][0] < LOW_CONFIDENCE


FOLD = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")  # Türkçe karakter -> ASCII karşılığı
TURKISH_CHARS = re.compile("[çğıöşüÇĞİÖŞÜ]")
ENGLISH_WORDS = {"the", "what", "how", "does", "is", "are", "why", "which", "when", "between", "of", "and",
                 "can", "with", "from", "difference", "explain", "who", "where", "it", "in", "to", "a", "an"}
AMBIGUOUS_WORDS = {"is", "it", "in", "to", "a", "an"}


def lower_tr(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()  # Python'un lower()'ı Türkçe İ/I'yı bilmez


def tokenize(text: str) -> list[str]:
    # ASCII'ye katlanır: "çözülür" ve "cozulur" aynı kelime sayılır (Türkçe karakter olmadan yazan çok)
    return [t[:STEM_LENGTH] for t in re.findall(r"\w+", lower_tr(text).translate(FOLD))]


def restore_turkish(query: str, chunks: list[dict]) -> str:
    """Türkçe karakter olmadan yazılmış kelimeleri ("cozulur") slaytlardaki yazımıyla ("çözülür") değiştirir.
    Embedding ve reranker karakter eksikse belirgin kötü skor veriyor (doğru sayfa 0.81 yerine 0.02 alabiliyor).
    shortcut: kelime dağarcığı her aramada parçalardan çıkarılır; yalnızca slaytlarda geçen kelimeler düzelir."""
    words = re.findall(r"\w+", query)
    lowered = {w.lower() for w in words}
    if lowered & (ENGLISH_WORDS - AMBIGUOUS_WORDS):
        return query
    counts = Counter(lower_tr(w) for c in chunks for w in re.findall(r"\w+", c["text"]) if "I" not in w)
    by_fold: dict[str, list[tuple[int, str]]] = {}
    for w, n in counts.items():
        by_fold.setdefault(w.translate(FOLD), []).append((n, w))

    def restore(word: str) -> str:
        plain = word.lower()
        options = by_fold.get(plain.translate(FOLD))
        if TURKISH_CHARS.search(word) or not options:
            return word
        best_count, best = max(options)
        return word if best == plain or counts[plain] >= best_count * 0.5 else best

    is_turkish = TURKISH_CHARS.search(query) or any(
        restore(w) != w for w in words if w.lower() not in AMBIGUOUS_WORDS)
    if lowered & AMBIGUOUS_WORDS and not is_turkish:
        return query
    return re.sub(r"\w+", lambda match: restore(match.group(0)), query)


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


def get_reranker():
    """Reranker'ı ilk çağrıda yükler (GPU'da yarı hassasiyet: sıralama fp32 ile aynı çıktı, daha hızlı)."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        cuda = torch.cuda.is_available()
        try:
            _reranker = CrossEncoder(RERANK_MODEL, device="cuda" if cuda else "cpu", max_length=512,
                                     model_kwargs={"torch_dtype": torch.float16 if cuda else torch.float32})
        except OSError as error:  # ilk kullanımda indirme gerekir, internet yoksa buraya düşer
            raise RuntimeError(f"Reranker modeli ({RERANK_MODEL}, ~2.3 GB) yüklenemedi: {error}") from error
    return _reranker


def load(allow_empty: bool = False):
    """(model, embeddings, chunks). allow_empty: index yoksa boş kütüphaneyle başla (arayüz için)."""
    if not INDEX_PATH.exists() and not allow_empty:
        sys.exit("index.pt yok, önce build_index.py çalıştır.")
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    get_reranker()  # ilk soru yavaşlamasın, indirme/yükleme hatası başta görünsün
    if not INDEX_PATH.exists():
        return SentenceTransformer(MODEL_NAME, device=device), None, []
    index = torch.load(INDEX_PATH, weights_only=True)
    model = SentenceTransformer(index["model"], device=device)
    return model, index["embeddings"].to(device), index["chunks"]


def search(query: str, model, embeddings: torch.Tensor, chunks: list[dict],
           k: int = TOP_K) -> list[tuple[float, dict]]:
    """İlk RERANK_CANDIDATES aday hybrid skorla bulunur, reranker ile sıralanır. Skor: reranker olasılığı (0–1).
    k adaydan büyükse kalan sonuçlar hybrid sırasıyla ve 0.0 skorla arkadan gelir (sıra ölçümü için)."""
    query = restore_turkish(query, chunks)
    q = model.encode(query, prompt=QUERY_PREFIX, normalize_embeddings=True, convert_to_tensor=True)
    dense = embeddings @ q  # vektörler normalize: dot product = cosine
    lexical = bm25_scores(query, chunks).to(dense.device)
    mixed = (1 - HYBRID_WEIGHT) * minmax(dense) + HYBRID_WEIGHT * minmax(lexical)
    ranked = top_pages(mixed, chunks, max(k, RERANK_CANDIDATES))
    head, rest = ranked[:RERANK_CANDIDATES], ranked[RERANK_CANDIDATES:]
    logits = get_reranker().predict([(query, c["text"]) for _, c in head], batch_size=16,
                                    activation_fn=torch.nn.Identity(), show_progress_bar=False)
    reranked = sorted(((1 / (1 + math.exp(-float(x))), c) for x, (_, c) in zip(logits, head)),
                      key=lambda r: -r[0])
    return (reranked + [(0.0, c) for _, c in rest])[:k]


def describe(rank: int, score: float, c: dict, score_word: str = "skor", page_word: str = "sayfa",
             digits: int = 3) -> str:
    first, last = c["first_page"], c["last_page"]
    pages = str(first) if first == last else f"{first}-{last}"
    return f"{rank}. {c['pdf']}, {page_word} {pages} ({score_word} {score:.{digits}f})"


def show(query: str, results: list[tuple[float, dict]], chunks: list[dict]) -> None:
    if results and not visible(results):
        print(f"\nSlaytlarda ilgili bir sonuç bulunamadı (en iyi skor {results[0][0]:.3f}, "
              f"gösterim eşiği {MIN_SCORE:.2f}).")
        return
    results = unique(visible(results))
    if is_low_confidence(results):
        print(f"\nUyarı: en iyi skor {results[0][0]:.3f} < {LOW_CONFIDENCE:.2f}; "
              "bu sorunun cevabı slaytlarda olmayabilir. Sonuçlar yine de aşağıda.")
    elif results:  # düşük skorda cümle seçmek yanıltıcı olur
        from answer import extract_answer  # answer.py bu dosyayı içe aktarır, döngü olmasın diye burada

        units = extract_answer(query, results, chunks)
        print("\nCevabı en çok içeren slayt cümleleri:" if units else "\nNet bir cümle bulunamadı; aşağıdaki sayfalara bak.")
        for text, pdf, page in units:
            print(f"  - {text} ({pdf}, sayfa {page})")
    for rank, (score, c) in enumerate(results, start=1):
        print(f"\n{describe(rank, score, c)}")
        print(f"   {c['text'][:250]}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model, embeddings, chunks = load()
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show(query, search(query, model, embeddings, chunks, k=DISPLAY_POOL), chunks)
        return
    while True:
        try:
            query = input("\nSoru (çıkmak için boş bırak): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        show(query, search(query, model, embeddings, chunks, k=DISPLAY_POOL), chunks)


if __name__ == "__main__":
    main()
