from calibrate import is_english
from evaluate import first_hit_rank, is_hit, parse_own, parse_pages, summarize

assert is_english("What is head-of-line blocking?") and is_english("how does round robin work")
assert not is_english("Semafor nedir?") and not is_english("TCP uclu el sikisma nasil yapilir")
assert not is_english("What is bu şey?")  # Türkçe harf varsa Türkçe sayılır
assert not is_english("PCB") and not is_english("")  # tek kelimelik/boş sorgu Türkçe varsayılır

assert parse_pages("4, 6-8") == [4, 6, 7, 8]
text = """# yorum
Semafor nedir? | ders6.pdf: 19, 20 ; ders7.pdf: 19-20

a | b sorusu | x.pdf: 3
"""
assert parse_own(text) == [
    {"q": "Semafor nedir?", "answers": {"ders6.pdf": [19, 20], "ders7.pdf": [19, 20]}},
    {"q": "a | b sorusu", "answers": {"x.pdf": [3]}},  # sorudaki "|" korunur
]
for bad in ["sadece soru", "soru | x.pdf", "soru | x.pdf: abc", "| x.pdf: 3"]:
    try:
        parse_own(bad)
    except ValueError as error:
        assert "satır 1" in str(error)
    else:
        raise AssertionError(bad)


def chunk(pdf, first, last):
    return {"pdf": pdf, "first_page": first, "last_page": last}


answers = {"a.pdf": [7]}
assert is_hit(chunk("a.pdf", 6, 7), answers)  # birleşik parça sayfayı kapsıyor
assert not is_hit(chunk("a.pdf", 8, 9), answers)
assert not is_hit(chunk("b.pdf", 7, 7), answers)  # sayfa aynı, PDF farklı

results = [(0.9, chunk("b.pdf", 7, 7)), (0.8, chunk("a.pdf", 7, 7))]
assert first_hit_rank(results, answers) == 2
assert first_hit_rank(results[:1], answers) is None

m = summarize([1, 2, 10, None])
assert m["hit@1"] == 0.25 and m["hit@5"] == 0.5
assert abs(m["mrr"] - (1 + 0.5 + 0.1) / 4) < 1e-9
print("OK")
