from calibrate import is_english
from evaluate import (bootstrap_ci, first_hit_rank, is_hit, parse_own, parse_pages, per_question, read_cases,
                      summarize, wilson_ci)

low, high = wilson_ci(5, 10)
assert abs(low - 0.2366) < 1e-3 and abs(high - 0.7634) < 1e-3  # bilinen değer: 5/10 için Wilson aralığı
low, high = wilson_ci(24, 24)
assert 0.85 < low < 0.88 and high == 1.0  # hepsi doğru olsa da alt sınır 1.0 değil (bootstrap burada çöker)
assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(0, 10)[1] > 0.0  # hiç doğru yoksa üst sınır sıfır değil

assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)  # hepsi aynıysa belirsizlik yok
alternating = [1.0, 0.0] * 10  # ortalama 0.5
low, high = bootstrap_ci(alternating)
assert low <= 0.5 <= high and 0.0 < low and high < 1.0
assert bootstrap_ci(alternating) == (low, high)  # sabit tohum: tekrarlanabilir
wide, narrow = bootstrap_ci([1.0, 0.0] * 10), bootstrap_ci([1.0, 0.0] * 100)
assert wide[1] - wide[0] > narrow[1] - narrow[0]  # soru sayısı arttıkça aralık daralır
assert per_question([1, 2, None, 6])["mrr"] == [1.0, 0.5, 0.0, 1 / 6]  # MRR örneği: sıra 1, 2, yok, 6
assert per_question([1, 2, None, 6])["hit@5"] == [1.0, 1.0, 0.0, 0.0]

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

assert {c["group"] for c in read_cases(holdout=False)} == {"temel", "zor", "en", "benim"}
assert sum(c["group"] == "holdout" for c in read_cases(holdout=True)) == 45
print("OK")
