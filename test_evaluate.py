from evaluate import first_hit_rank, is_hit, summarize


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
