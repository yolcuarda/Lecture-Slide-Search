import tempfile
from pathlib import Path

import pymupdf
import torch

from build_index import add_pdf, chunk_pages, clean_text, remove_pdf, split_long


class FakeModel:  # gerçek modeli yüklemeden ekleme akışını dener
    max_seq_length = 1000

    def tokenizer(self, text, verbose=False):
        return {"input_ids": text.split()}

    def encode(self, texts, **kwargs):
        return torch.ones(len(texts), 4)


def make_pdf(path, text):
    path.parent.mkdir(exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((50, 50), text)
    doc.save(path)
    doc.close()
    return path


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    library, index = tmp / "pdfs", tmp / "index.pt"

    def add(src, embeddings, chunks):
        return add_pdf(src, FakeModel(), "fake", embeddings, chunks, library, index)

    e, c, msg = add(make_pdf(tmp / "in" / "a.pdf", "birinci ders"), None, [])  # boş kütüphane
    assert msg == ("added", 1) and len(e) == len(c) == 1 and (library / "a.pdf").exists()
    e, c, msg = add(make_pdf(tmp / "in" / "b.pdf", "ikinci ders"), e, c)  # eskiler korunur
    assert [x["pdf"] for x in c] == ["a.pdf", "b.pdf"]
    saved = torch.load(index, weights_only=True)
    assert len(saved["chunks"]) == len(saved["embeddings"]) == 2

    original = (library / "a.pdf").read_bytes()
    assert add(library / "a.pdf", e, c)[2][0] == "exists"
    assert add(make_pdf(tmp / "other" / "a.pdf", "başka"), e, c)[2][0] == "name_conflict"
    assert (library / "a.pdf").read_bytes() == original  # üzerine yazılmaz
    (tmp / "in" / "broken.pdf").write_bytes(b"pdf degil")
    assert add(tmp / "in" / "broken.pdf", e, c)[2][0] == "unreadable"
    assert add(make_pdf(tmp / "in" / "empty.pdf", ""), e, c)[2][0] == "no_text"
    assert sorted(p.name for p in library.iterdir()) == ["a.pdf", "b.pdf"]  # reddedilen kopyalanmaz
    assert len(torch.load(index, weights_only=True)["chunks"]) == 2

    def remove(name, embeddings, chunks):
        return remove_pdf(name, embeddings, chunks, "fake", library, index)

    e = torch.tensor([[1.0] * 4, [2.0] * 4])  # hangi vektörün kaldığını ayırt eder
    assert remove("yok.pdf", e, c)[1] == c
    e2, c2, moved = remove("a.pdf", e, c)
    assert [x["pdf"] for x in c2] == ["b.pdf"] and e2.tolist() == [[2.0] * 4]  # vektör ve metin eşleşir
    assert moved == library / "removed" / "a.pdf" and moved.read_bytes() == original
    assert not (library / "a.pdf").exists()
    assert len(torch.load(index, weights_only=True)["chunks"]) == 1

    e3, c3, _ = add(moved, e2, c2)  # geri eklenebilir
    assert [x["pdf"] for x in c3] == ["b.pdf", "a.pdf"]
    assert remove("a.pdf", e3, c3)[2].name == "a (2).pdf"  # eski kopyanın üzerine yazılmaz
    assert remove("b.pdf", e2, c2)[:2] == (None, []) and not index.exists()  # son PDF

    e, c, _ = add(tmp / "in" / "a.pdf", None, [])
    e, c, _ = add(tmp / "in" / "b.pdf", e, c)
    (library / "a.pdf").unlink()
    e, c, msg = add(make_pdf(tmp / "again" / "a.pdf", "yeni metin"), e, c)
    assert msg[0] == "added" and (library / "a.pdf").exists()
    assert [x["pdf"] for x in c] == ["b.pdf", "a.pdf"] and len(e) == 2 and "yeni metin" in c[1]["text"]


noisy = "Bölüm 03 – Taşıma Katmanı \nSlayt – 69  \n \n\nAçık  sonuç Slayt 49 Introduction: 1-31  son"
assert clean_text(noisy) == "Açık ⇒ sonuç son"  # madde ve slayt işareti gider, ⇒ kalır, bilinmeyen kod silinir
assert clean_text("Slaytlar 5 saniye sürer") == "Slaytlar 5 saniye sürer"  # kelime içi "Slayt" bozulmaz

footer = """1.28
Silberschatz, Galvin and Gagne ©2009
Operating System Concepts with Java – 8th Edition
"""
# slayt numarası alt yazıyla birlikte gider, içerikteki sayı kalır
assert clean_text(footer + """Zaman Paylaşımı
2.5 saniye""") == "Zaman Paylaşımı 2.5 saniye"


def spans(pages):
    return [(c["first_page"], c["last_page"]) for c in chunk_pages(pages, "x.pdf", min_words=3)]


long, short = "a b c d", "a"

assert spans([long, long]) == [(1, 1), (2, 2)]
assert spans([short, long, long]) == [(1, 2), (3, 3)]  # kısa sayfa sonrakine eklenir
assert spans([long, short]) == [(1, 2)]  # sondaki kısa sayfa öncekine eklenir
assert spans([short]) == [(1, 1)]  # tek kısa sayfa kaybolmaz
assert spans(["", long, ""]) == [(2, 2)]  # boş sayfa numarayı kaydırmaz
assert spans(["", ""]) == []

pieces = split_long({"first_page": 7, "text": "a b c d e"}, lambda t: len(t.split()), max_tokens=2)
assert " ".join(p["text"] for p in pieces) == "a b c d e"  # kelime kaybolmaz
assert all(len(p["text"].split()) <= 2 and p["first_page"] == 7 for p in pieces)
print("OK")
