import torch

from search import top_pages


def chunk(page):
    return {"pdf": "x.pdf", "first_page": page, "last_page": page}


chunks = [chunk(1), chunk(2), chunk(2), chunk(3)]  # 2. sayfa ikiye bölünmüş
results = top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=3)

assert [c["first_page"] for _, c in results] == [2, 3, 1]  # skora göre sıralı, sayfa tekrarı yok
assert abs(results[0][0] - 0.9) < 1e-6  # bölünmüş sayfada iyi olan yarının skoru
assert len(top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=10)) == 3  # k > sayfa sayısı
from search import LOW_CONFIDENCE, MIN_SCORE, is_low_confidence, visible

shown = visible([(MIN_SCORE + 0.1, chunk(1)), (MIN_SCORE, chunk(2)), (MIN_SCORE - 0.01, chunk(3))])
assert [c["first_page"] for _, c in shown] == [1, 2]  # eşiğin altı gizlenir, eşitse kalır
assert visible([(MIN_SCORE - 0.1, chunk(1))]) == []
assert MIN_SCORE < LOW_CONFIDENCE  # uyarı bölgesi (0.80–0.82) görünür kalır

assert is_low_confidence([(LOW_CONFIDENCE - 0.01, chunk(1))])
assert not is_low_confidence([(LOW_CONFIDENCE, chunk(1))])
assert not is_low_confidence([])  # sonuç yoksa uyarı değil, boş liste
print("OK")
