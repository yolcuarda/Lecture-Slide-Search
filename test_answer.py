import tempfile
from pathlib import Path

import pymupdf

import answer
import search
from answer import extract_answer, page_units

# slayt: başlık satırı, madde işaretli satırlar, devam satırı, çok kısa parça
raw = "Başlık Konusu\n•\nBirinci madde burada yazıyor ve\ndevam satırı var\n• Kısa\n• İkinci madde de çok daha uzun bir cümle yazıyor"
title, units = page_units(raw)
assert title == "Başlık Konusu"
assert units == ["Birinci madde burada yazıyor ve devam satırı var",
                 "İkinci madde de çok daha uzun bir cümle yazıyor"]  # "Kısa" elenir
long_paragraph = "Bu cümle yeterince uzun ve burada sona eriyor. " * 20  # madde işareti yok, 300+ karakter -> cümlelere bölünür
assert len(page_units(long_paragraph)[1]) == 20
numbered = "Bölüm 03 – Taşıma Katmanı Slayt – 101 " + "1. Problemi yok say: sistemde kilitlenme olmayacağını varsay. " * 8
parts = page_units(numbered)[1]
assert all("Slayt" not in p and "Bölüm 03" not in p for p in parts)  # slayt işaretleri atılır
assert all(not p.endswith(" 1.") and len(p) > 40 for p in parts)  # "1." tek başına cümle olmaz


class FakeReranker:  # "kuantum" geçen cümleyi en alakalı bulur
    def predict(self, pairs, **kwargs):
        return [5.0 if "kuantum" in text else (-1.0 if "ilgisiz" in text else 0.5) for _, text in pairs]


def make_pdf(path, lines):
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((50, 60 + 20 * i), line)
    doc.save(path)
    doc.close()


UNITS = ["Bu madde ilgisiz bir bilgi veriyor burada", "Zaman kuantumu kadar işlem çalışır sonra kesilir",
         "Üçüncü madde de sıradan bir bilgidir", "Dördüncü madde de sıradan bir bilgidir"]
answer.page_units = lambda raw: ("Zaman Dilimleme", UNITS)  # yerleşik font madde işaretini bozduğu için birimler sabit

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    make_pdf(tmp / "x.pdf", ["boş sayfa"])
    make_pdf(tmp / "y.pdf", ["boş sayfa"])
    chunk = {"pdf": "x.pdf", "first_page": 1, "last_page": 1, "text": ""}
    search._reranker = FakeReranker()
    out = extract_answer("kuantum nedir", [(0.9, chunk)], [{"text": "kuantum"}], tmp)
    assert out[0] == ("Zaman kuantumu kadar işlem çalışır sonra kesilir", "x.pdf", 1)  # en yüksek skorlu cümle
    assert all("ilgisiz" not in u for u, _, _ in out)  # eşik altındaki cümle (logit < 0) gösterilmez
    assert len(out) == answer.SUMMARY_SENTENCES  # en fazla bu kadar cümle
    # aynı cümleler ikinci PDF'te de varsa tekrar edilmez (ders6/ders7 gibi)
    twin = {"pdf": "y.pdf", "first_page": 1, "last_page": 1, "text": ""}
    out2 = extract_answer("kuantum nedir", [(0.9, chunk), (0.8, twin)], [{"text": "kuantum"}], tmp)
    assert len({u for u, _, _ in out2}) == len(out2) and all(pdf == "x.pdf" for _, pdf, _ in out2)
    assert extract_answer("x", [(0.9, {"pdf": "yok.pdf", "first_page": 1, "last_page": 1, "text": ""})],
                          [{"text": "x"}], tmp) == []  # dosya yoksa boş, hata değil
print("OK")

assert answer.is_garbled("? pak t ana tar a a c ğ Devre Anahtarlama ile Paket Anahtarlama arasındaki temel fark")  # kopuk ğ
assert answer.is_garbled("Define 4. 1 0 , 3. burst CPU next the for value p a b c d e")  # çok tek harf
assert not answer.is_garbled("Uçlar öncelikle bir P2P ağına bağlanmalıdır ve n tane işlem düşünülür")  # normal cümle

assert answer.is_heading("Kalıcı Olmayan HTTP (Non-Persistent HTTP)")
assert answer.is_heading("2. İstek-Cevap (Request-Response) Etkileşimi")
assert not answer.is_heading("Gerçek zamanlı öncelik aralığı: 0’dan 99’a")  # ":" içerir
assert not answer.is_heading("Round Robin işlemi kesilir ve hazır kuyruğunun sonuna eklenir.")  # küçük harfle başlayan kelimeler, noktalı
assert not answer.is_heading("Semaforlar süreç senkronizasyonunda ve çoklu iş parçacığında çok kullanışlıdır")  # çoğu küçük harf

_title, _units = page_units("Kalıcı Olmayan HTTP (Non-Persistent HTTP)\nİstemci cümlesi burada yer alır ve yeterince uzundur.\n"
                            "İkinci Başlık Burada Yer Alır\nİkinci paragraf cümlesi de yeterince uzundur burada.")
assert _units == ["İstemci cümlesi burada yer alır ve yeterince uzundur.", "İkinci paragraf cümlesi de yeterince uzundur burada."]
assert _title.startswith("Kalıcı Olmayan HTTP")  # başlık birimlere karışmaz, sayfa başlığı olur
