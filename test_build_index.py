from build_index import chunk_pages, clean_text, split_long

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
