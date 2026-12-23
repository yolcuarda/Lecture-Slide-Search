import tempfile
from pathlib import Path

import pymupdf

import torch

from app import TEXTS, build_ui, escape_markdown, format_page_text, render_pages

assert TEXTS["tr"].keys() == TEXTS["en"].keys()  # bir dilde unutulan metin olmasın

raw = "Semafor\n\nbirinci madde\nikinci  sonuç\n \n• \nüçüncü\n"
assert format_page_text(raw) == "Semafor\n• birinci madde\n   ◦ ikinci ⇒ sonuç\n• üçüncü"

with tempfile.TemporaryDirectory() as tmp:
    doc = pymupdf.open()
    for width in (100, 200, 300):  # genişlik, hangi sayfanın çizildiğini ayırt eder
        doc.new_page(width=width, height=100)
    doc.save(Path(tmp) / "x.pdf")
    doc.close()

    images = render_pages({"pdf": "x.pdf", "first_page": 2, "last_page": 3}, Path(tmp))

    missing = {"pdf": "yok.pdf", "first_page": 1, "last_page": 1, "text": "dizindeki metin"}
    ui = build_ui(None, torch.zeros(1, 4), [missing], pdf_dir=Path(tmp), index_path=Path(tmp) / "index.pt")
    open_result = next(f.fn for f in ui.fns.values() if f.name == "open_result")
    assert open_result(0, [(0.9, missing)], "tr") == ("dizindeki metin", None)

assert [caption for _, caption in images] == ["sayfa 2", "sayfa 3"]
assert images[0][0].width < images[1][0].width  # 1 tabanlı sayfa numarası doğru sayfaya gidiyor
assert abs(images[0][0].width - 200 * 110 / 72) <= 1
assert escape_markdown("a_*b.pdf") == r"a\_\*b.pdf"
assert escape_markdown("1. madde") == r"1\. madde"
assert escape_markdown("- madde") == r"\- madde"
print("OK")
