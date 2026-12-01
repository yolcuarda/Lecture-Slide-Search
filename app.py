"""Gradio arayüzü: python app.py -> http://127.0.0.1:7860"""
from pathlib import Path

import gradio as gr
import pymupdf

from build_index import FOOTER, INDEX_PATH, MODEL_NAME, PDF_DIR, add_pdf
from search import describe, load, search

DPI = 110

# yalnızca arayüz metinleri; arama dilden bağımsız (model çok dilli)
TEXTS = {
    "tr": {
        "score": "skor", "page": "sayfa", "question": "Soru", "placeholder": "Örn: Semafor nedir?",
        "search": "Ara", "results": "Sonuçlar", "page_text": "Sayfa metni", "page_image": "Sayfa görüntüsü",
        "add_pdf": "PDF ekle", "files": "PDF dosyaları", "add_button": "Ekle ve indeksle",
        "library": "Aranan PDF'ler", "empty": "Henüz PDF yok. Aramaya başlamak için PDF ekle.",
        "pick_first": "Önce PDF seç.", "add_first": "Önce PDF ekle.", "ask_first": "Önce bir soru yaz.",
        "missing": "{} pdfs/ klasöründe yok; build_index.py'yi tekrar çalıştır.",
        "added": "eklendi ({} parça).", "exists": "zaten ekli.",
        "name_conflict": "aynı adlı farklı bir dosya var, adını değiştirip tekrar ekle.",
        "unreadable": "okunamadı ({}).",
        "no_text": "metin bulunamadı (taranmış/görsel PDF olabilir, OCR yok).",
    },
    "en": {
        "score": "score", "page": "page", "question": "Question", "placeholder": "E.g. What is a semaphore?",
        "search": "Search", "results": "Results", "page_text": "Page text", "page_image": "Page preview",
        "add_pdf": "Add PDF", "files": "PDF files", "add_button": "Add and index",
        "library": "Searched PDFs", "empty": "No PDFs yet. Add a PDF to start searching.",
        "pick_first": "Choose a PDF first.", "add_first": "Add a PDF first.", "ask_first": "Type a question first.",
        "missing": "{} is not in the pdfs/ folder; run build_index.py again.",
        "added": "added ({} chunks).", "exists": "already added.",
        "name_conflict": "a different file with the same name exists; rename it and try again.",
        "unreadable": "could not be read ({}).",
        "no_text": "no text found (it may be a scanned PDF; there is no OCR).",
    },
}

# Sembol fontları (Wingdings, Webdings, Symbol) metne özel kod olarak çıkıyor; bu slaytlardaki karşılıkları
BULLETS = {0xF06E: "•", 0xF0B7: "•", 0xF076: "•", 0xF097: "•", 0xF06C: "◦", 0xF034: "▸"}
SYMBOLS = {0xF05B: "→", 0xF0AE: "→", 0xF0DE: "⇒", 0xF0BA: "≡", 0xF0B9: "≠", 0xF0A3: "≤", 0xF061: "α",
           0xF074: "τ", 0xF03D: "=", 0xF02B: "+", 0xF02D: "−", 0xF028: "(", 0xF029: ")", 0xF04A: "☺"}


def format_page_text(raw: str) -> str:
    """Yalnızca ekran için: satırları korur, tek kalan madde işaretini alttaki satırla birleştirir."""
    lines, bullet = [], ""
    for line in FOOTER.sub("", raw).translate(BULLETS | SYMBOLS).splitlines():
        line = line.strip()
        if line in {"•", "◦", "▸"}:
            bullet = line
        elif line:
            if bullet:
                line = f"{bullet} {line}"
            elif line[0] in "•◦▸":
                line = f"{line[0]} {line[1:].lstrip()}"
            lines.append("   " + line if line[0] in "◦▸" else line)  # alt maddeler içeride
            bullet = ""
    return "\n".join(lines)


def pdf_path(chunk: dict, pdf_dir, lang: str = "tr"):
    path = pdf_dir / chunk["pdf"]
    if not path.exists():
        raise gr.Error(TEXTS[lang]["missing"].format(chunk["pdf"]))
    return path


def page_numbers(chunk: dict) -> range:
    return range(chunk["first_page"], chunk["last_page"] + 1)


def render_pages(chunk: dict, pdf_dir=PDF_DIR, lang: str = "tr") -> list:
    """Parçanın kapsadığı sayfaları (görsel, altyazı) listesi olarak döndürür."""
    word = TEXTS[lang]["page"]
    with pymupdf.open(pdf_path(chunk, pdf_dir, lang)) as doc:
        return [(doc[n - 1].get_pixmap(dpi=DPI).pil_image(), f"{word} {n}") for n in page_numbers(chunk)]


def read_text(chunk: dict, pdf_dir=PDF_DIR, lang: str = "tr") -> str:
    word = TEXTS[lang]["page"]
    with pymupdf.open(pdf_path(chunk, pdf_dir, lang)) as doc:
        return "\n\n".join(f"— {word} {n} —\n{format_page_text(doc[n - 1].get_text())}"
                           for n in page_numbers(chunk))


def library_summary(chunks: list[dict], lang: str = "tr") -> str:
    names = sorted({c["pdf"] for c in chunks})
    if not names:
        return TEXTS[lang]["empty"]
    return f"**{TEXTS[lang]['library']} ({len(names)}):** " + " · ".join(names)


def build_ui(model, embeddings, chunks, model_name: str = MODEL_NAME,
             pdf_dir=PDF_DIR, index_path=INDEX_PATH) -> gr.Blocks:
    # ikisi birlikte tek atamayla değişir; arama yarım güncellenmiş veri görmez
    library = {"data": (embeddings, chunks)}

    def upload(files: list[str] | None, lang: str):
        if not files:
            gr.Warning(TEXTS[lang]["pick_first"])
            return gr.skip(), gr.skip(), gr.skip()
        messages = []
        for file in files:
            current, current_chunks = library["data"]
            current, current_chunks, (state, detail) = add_pdf(Path(file), model, model_name, current,
                                                               current_chunks, pdf_dir, index_path)
            if current is not None:
                current = current.to(model.device)
            library["data"] = (current, current_chunks)
            messages.append(f"- {Path(file).name}: {TEXTS[lang][state].format(detail)}")
        return "\n".join(messages), library_summary(library["data"][1], lang), None

    def run_search(query: str, lang: str):
        embeddings, chunks = library["data"]
        if not query.strip() or not chunks:
            gr.Warning(TEXTS[lang]["add_first" if not chunks else "ask_first"])
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()  # eski sonuçlar ekranda kalır
        found = search(query.strip(), model, embeddings, chunks)
        return result_list(found, 0, lang), found, *open_result(0, found, lang)

    def result_list(found: list, selected: int, lang: str):
        t = TEXTS[lang]
        choices = [(describe(i + 1, score, c, t["score"], t["page"]), i) for i, (score, c) in enumerate(found)]
        return gr.Radio(choices=choices, value=selected, label=t["results"])

    def open_result(i: int, found: list, lang: str):
        chunk = found[i][1]
        return read_text(chunk, pdf_dir, lang), render_pages(chunk, pdf_dir, lang)

    def change_language(lang: str, found: list, selected: int | None):
        t = TEXTS[lang]
        if found:  # ekrandaki sonuçlar da yeni dile geçer, seçim korunur
            result_update = result_list(found, selected, lang)
            text_update, images = open_result(selected, found, lang)
            pages_update = gr.update(label=t["page_image"], value=images)
        else:
            result_update, text_update = gr.update(label=t["results"]), gr.skip()
            pages_update = gr.update(label=t["page_image"])
        return (library_summary(library["data"][1], lang), gr.update(label=t["add_pdf"]),
                gr.update(label=t["files"]), gr.update(value=t["add_button"]), "",
                gr.update(label=t["question"], placeholder=t["placeholder"]), gr.update(value=t["search"]),
                result_update, gr.update(label=t["page_text"]), text_update, pages_update)

    t = TEXTS["tr"]  # açılış dili
    with gr.Blocks(title="ders-rag", analytics_enabled=False) as ui:
        found = gr.State([])  # her kullanıcının kendi son sonuçları: (skor, parça)
        language = gr.Radio([("TR", "tr"), ("EN", "en")], value="tr", show_label=False,
                            container=False, elem_id="language")
        # sayfa yenilenince güncel liste
        summary = gr.Markdown(lambda: library_summary(library["data"][1]))
        with gr.Accordion(t["add_pdf"], open=not chunks) as add_section:
            files = gr.File(label=t["files"], file_count="multiple", file_types=[".pdf"], type="filepath")
            add_button = gr.Button(t["add_button"])
            status = gr.Markdown()
        # shortcut: tüm kullanıcılar tek kütüphaneyi paylaşır ve PDF silme yok;
        # uygulama başkalarına sunulacaksa kullanıcı başına ayrı index gerekir
        add_button.click(upload, [files, language], [status, summary, files])
        query = gr.Textbox(label=t["question"], placeholder=t["placeholder"])
        button = gr.Button(t["search"], variant="primary")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                results = gr.Radio(label=t["results"], choices=[])
                with gr.Accordion(t["page_text"], open=False) as text_section:
                    text = gr.Textbox(show_label=False, lines=15, max_lines=25, interactive=False)
            with gr.Column(scale=3):
                pages = gr.Gallery(label=t["page_image"], columns=1, height=800, object_fit="contain")

        gr.on([button.click, query.submit], run_search, [query, language], [results, found, text, pages])
        # .input yalnızca kullanıcı tıklayınca tetiklenir; arama sonrası çift çizim olmaz
        results.input(open_result, [results, found, language], [text, pages])
        language.input(change_language, [language, found, results],
                       [summary, add_section, files, add_button, status, query, button,
                        results, text_section, text, pages])
    return ui


if __name__ == "__main__":
    theme = gr.themes.Default(primary_hue="slate")  # varsayılan turuncu yerine sakin gri-mavi
    # yalnızca localhost, paylaşım linki yok
    css = "#language .wrap { justify-content: flex-end; }"  # dil seçeneği sağ üstte
    build_ui(*load(allow_empty=True)).launch(theme=theme, css=css, max_file_size="100mb")
