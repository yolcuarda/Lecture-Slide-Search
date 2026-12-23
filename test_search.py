import math

import torch

import search
from search import (LOW_CONFIDENCE, MIN_SCORE, bm25_scores, is_low_confidence, minmax, tokenize, top_pages,
                    visible)


def chunk(page, text=""):
    return {"pdf": "x.pdf", "first_page": page, "last_page": page, "text": text}


chunks = [chunk(1), chunk(2), chunk(2), chunk(3)]  # 2. sayfa ikiye bölünmüş
results = top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=3)

assert [c["first_page"] for _, c in results] == [2, 3, 1]  # skora göre sıralı, sayfa tekrarı yok
assert abs(results[0][0] - 0.9) < 1e-6  # bölünmüş sayfada iyi olan yarının skoru
assert len(top_pages(torch.tensor([0.1, 0.8, 0.9, 0.5]), chunks, k=10)) == 3  # k > sayfa sayısı

assert tokenize("İşletim Sistemleri IRAK") == ["islet", "siste", "irak"]  # Türkçe büyük harfler, ASCII'ye katlanır, kök = ilk 5 harf
assert tokenize("çözülür") == tokenize("cozulur") == ["cozul"]  # karakter eksik yazılsa da aynı kelime

vocab = [{"text": "Kilitlenmeler nasıl çözülür? TCP TCP segment ağ ağ ağ iş iş iş"}]
assert search.restore_turkish("Kilitlenmeler nasil cozulur?", vocab) == "Kilitlenmeler nasıl çözülür?"
assert search.restore_turkish("TCP ile ag", vocab) == "TCP ile ağ"  # slaytlardaki yazım gelir, bilinmeyen kelime ("ile") kalır
assert search.restore_turkish("What is a process?", vocab) == "What is a process?"  # İngilizce soruda "is" -> "iş" olmaz
assert search.restore_turkish("nasıl çözülür", vocab) == "nasıl çözülür"  # zaten Türkçe karakterli: dokunulmaz
vocab = [{"text": "işlem iş parçacığı şu an çalışan DNS'in görevi IP FIFO Internet TCP"}]
for typed, expected in [("Islem nedir?", "işlem nedir?"), ("Is parcacigi nedir?", "iş parçacığı nedir?"),
                        ("Su an calisan islem", "şu an çalışan işlem"), ("DNS'in gorevi", "DNS'in görevi"),
                        ("ip fifo internet", "ip fifo internet"), ("IP adresi", "IP adresi"),
                        ("Is TCP reliable?", "Is TCP reliable?"), ("What is islem?", "What is islem?")]:
    assert search.restore_turkish(typed, vocab) == expected, typed
texts = [{"text": "semafor kilit"}, {"text": "ağ paket"}]
sc = bm25_scores("Semaforlar nedir?", texts)  # "semaforlar" -> "semaf", parçadaki "semafor" ile eşleşir
assert sc[0] > 0 and sc[1] == 0
assert bm25_scores("hiç yok", texts).sum() == 0  # eşleşme yoksa sıfır
assert minmax(torch.tensor([0.0, 0.0])).tolist() == [0.0, 0.0]  # hepsi eşitse bölme hatası yok
assert minmax(torch.tensor([1.0, 3.0])).tolist() == [0.0, 1.0]

shown = visible([(MIN_SCORE + 0.1, chunk(1)), (MIN_SCORE, chunk(2)), (MIN_SCORE - 0.001, chunk(3))])
assert [c["first_page"] for _, c in shown] == [1, 2]  # eşiğin altı gizlenir, eşitse kalır
assert visible([(MIN_SCORE - 0.001, chunk(1))]) == []
assert MIN_SCORE < LOW_CONFIDENCE  # uyarı bölgesi görünür kalır
assert is_low_confidence([(LOW_CONFIDENCE - 0.001, chunk(1))])
assert not is_low_confidence([(LOW_CONFIDENCE, chunk(1))])
assert not is_low_confidence([])  # sonuç yoksa uyarı değil, boş liste


class FakeModel:  # anlam sırası: a > b > c
    def encode(self, query, **kwargs):
        return torch.tensor([1.0, 0.0])


class FakeReranker:  # reranker b'yi öne alır, a'yı zayıf bulur
    LOGITS = {"a": -5.0, "b": 3.0, "c": 0.0}

    def predict(self, pairs, **kwargs):
        return [self.LOGITS[text] for _, text in pairs]


library = [chunk(1, "a"), chunk(2, "b"), chunk(3, "c")]
embeddings = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
search._reranker, search.RERANK_CANDIDATES = FakeReranker(), 2  # adaylar: a, b (c adaya girmez)
ranked = search.search("zzz", FakeModel(), embeddings, library, k=3)
assert [c["first_page"] for _, c in ranked] == [2, 1, 3]  # reranker adayları yeniden sıraladı, c arkadan geldi
assert abs(ranked[0][0] - 1 / (1 + math.exp(-3.0))) < 1e-9 and abs(ranked[1][0] - 1 / (1 + math.exp(5.0))) < 1e-9
assert ranked[2][0] == 0.0  # aday dışı: yalnızca sıra için, skor 0
assert [c["first_page"] for _, c in search.search("zzz", FakeModel(), embeddings, library, k=1)] == [2]
print("OK")

slide = "semafor tamsayı değişken acquire release iki standard işlem meşgul bekleme gerektirmeyen senkronizasyon aracı"
dup = [(0.9, {"pdf": "a.pdf", "text": slide}), (0.8, {"pdf": "b.pdf", "text": slide + " fazladan"}),
       (0.7, {"pdf": "a.pdf", "text": slide}), (0.6, {"pdf": "b.pdf", "text": "kilitlenme dört şart karşılıklı dışlama"})]
assert [s for s, _ in search.unique(dup)] == [0.9, 0.7, 0.6]  # başka PDF'teki kopya elenir, aynı PDF'teki (zaten top_pages'te) ve farklı slayt kalır
assert len(search.unique(dup, k=1)) == 1
