import torch

from search import top_pages


def chunk(page):
    return {"pdf": "x.pdf", "first_page": page, "last_page": page}


chunks = [chunk(1), chunk(2), chunk(2), chunk(3)]  # 2. sayfa ikiye bölünmüş
results = top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=3)

assert [c["first_page"] for _, c in results] == [2, 3, 1]  # skora göre sıralı, sayfa tekrarı yok
assert abs(results[0][0] - 0.9) < 1e-6  # bölünmüş sayfada iyi olan yarının skoru
assert len(top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=10)) == 3  # k > sayfa sayısı
from search import (ENGLISH_OFFSET, LOW_CONFIDENCE, MIN_SCORE, bm25_scores, is_english, is_low_confidence,
                    minmax, score_offset, tokenize, visible)

assert is_english("What is head-of-line blocking?") and is_english("how does round robin work")
assert not is_english("Semafor nedir?") and not is_english("TCP uclu el sikisma nasil yapilir")
assert not is_english("What is bu şey?")  # Türkçe harf varsa Türkçe sayılır
assert not is_english("PCB") and not is_english("")  # tek kelimelik/boş sorgu Türkçe varsayılır
assert score_offset("What is a semaphore?") == ENGLISH_OFFSET and score_offset("Semafor nedir?") == 0.0
borderline = [(MIN_SCORE - ENGLISH_OFFSET + 0.001, chunk(1))]
assert visible(borderline) == [] and visible(borderline, ENGLISH_OFFSET) == borderline  # kayma eşiği düşürür
assert is_low_confidence([(LOW_CONFIDENCE - 0.01, chunk(1))])
assert not is_low_confidence([(LOW_CONFIDENCE - 0.01, chunk(1))], ENGLISH_OFFSET)

assert tokenize("İşletim Sistemleri IRAK") == ["işlet", "siste", "ırak"]  # Türkçe büyük harfler, kök = ilk 5 harf
texts = [{"text": "semafor kilit"}, {"text": "ağ paket"}]
sc = bm25_scores("Semaforlar nedir?", texts)  # "semaforlar" -> "semaf", parçadaki "semafor" ile eşleşir
assert sc[0] > 0 and sc[1] == 0
assert bm25_scores("hiç yok", texts).sum() == 0  # eşleşme yoksa sıfır
assert minmax(torch.tensor([0.0, 0.0])).tolist() == [0.0, 0.0]  # hepsi eşitse bölme hatası yok
assert minmax(torch.tensor([1.0, 3.0])).tolist() == [0.0, 1.0]
ranked = top_pages(torch.tensor([0.1, 0.9]), [chunk(1), chunk(2)], k=2, shown=torch.tensor([7.0, 8.0]))
assert [(s_, c["first_page"]) for s_, c in ranked] == [(8.0, 2), (7.0, 1)]  # sıra scores'a, görünen skor shown'a göre

shown = visible([(MIN_SCORE + 0.1, chunk(1)), (MIN_SCORE, chunk(2)), (MIN_SCORE - 0.01, chunk(3))])
assert [c["first_page"] for _, c in shown] == [1, 2]  # eşiğin altı gizlenir, eşitse kalır
assert visible([(MIN_SCORE - 0.1, chunk(1))]) == []
assert MIN_SCORE < LOW_CONFIDENCE  # uyarı bölgesi (0.80–0.82) görünür kalır

assert is_low_confidence([(LOW_CONFIDENCE - 0.01, chunk(1))])
assert not is_low_confidence([(LOW_CONFIDENCE, chunk(1))])
assert not is_low_confidence([])  # sonuç yoksa uyarı değil, boş liste
print("OK")
