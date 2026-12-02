"""Gradio arayüzü: python app.py -> http://127.0.0.1:7860"""
import html
import re
from functools import partial
from pathlib import Path

import gradio as gr
import pymupdf

from answer import extract_answer, format_page_text  # format_page_text: testler bu adla da içe aktarır
from build_index import INDEX_PATH, MODEL_NAME, PDF_DIR, add_pdf, remove_pdf
from search import DISPLAY_POOL, LOW_CONFIDENCE, MIN_SCORE, describe, is_low_confidence, load, search, unique, visible

DPI = 110

CSS = """
#language .wrap { justify-content: flex-end; }  /* dil seçeneği sağ üstte */
#library-overlay { position: fixed; inset: 0; z-index: 1000; padding: 24px;
  background: rgba(0, 0, 0, .65); align-items: center; justify-content: center; }
#library-dialog { flex-grow: 0 !important; height: fit-content; width: min(640px, 100%);
  max-height: 80vh; overflow-y: auto; flex-wrap: nowrap; padding: 16px; border-radius: 12px;
  background: var(--body-background-fill); border: 1px solid var(--border-color-primary); }
#library-dialog > * { flex-shrink: 0; }
#library-close { align-self: flex-end; width: auto; }
.toast-wrap { top: auto !important; bottom: 16px; }  /* uyarı kutusu sağ üstteki dil seçeneğini kapatmasın */
"""
# pencere Esc tuşuyla da kapansın
HEAD = """<script>
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") document.querySelector("#library-close")?.click();
});
</script>"""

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
        "removed": "{} kaldırıldı. Dosya silinmedi: pdfs/removed/{}",
        "removed_no_file": "{} aramadan çıkarıldı (dosya pdfs/ klasöründe yoktu).{}",
        "remove_failed": "{} kaldırılırken hata oluştu ({}). Dosya başka bir programda açık olabilir.",
        "close": "Kapat",
        "low_confidence": "⚠️ **Bu sorunun cevabı slaytlarda olmayabilir.** En iyi sonucun skoru {:.3f}, "
                          "uyarı eşiği {:.2f}. Sonuçlar yine de aşağıda; kontrol et.",
        "summary_title": "**Cevabı en çok içeren slayt cümleleri:**",
        "no_sentence": "*Net bir cümle bulunamadı; aşağıdaki sayfalara bak.*",
        "no_results": "🚫 **Slaytlarda ilgili bir sonuç bulunamadı.** En iyi skor {:.3f}, "
                      "gösterim eşiği {:.2f}; bunun altındaki sonuçlar gizlenir.",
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
        "removed": "{} removed. The file was not deleted: pdfs/removed/{}",
        "removed_no_file": "{} removed from search (the file was not in pdfs/).{}",
        "remove_failed": "Error while removing {} ({}). The file may be open in another program.",
        "close": "Close",
        "low_confidence": "⚠️ **The answer may not be in the slides.** The best result scored {:.3f}, "
                          "below the warning threshold of {:.2f}. Results are shown below anyway; please check.",
        "summary_title": "**Slide sentences that best answer the question:**",
        "no_sentence": "*No clear sentence found; see the pages below.*",
        "no_results": "🚫 **No relevant result found in the slides.** The best score was {:.3f}, "
                      "below the display threshold of {:.2f}; results under it are hidden.",
    },
}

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


def pdf_names(chunks: list[dict]) -> list[str]:
    return sorted({c["pdf"] for c in chunks})


def library_label(chunks: list[dict], lang: str = "tr") -> str:
    return f"{TEXTS[lang]['library']} ({len(pdf_names(chunks))})"


def build_ui(model, embeddings, chunks, model_name: str = MODEL_NAME,
             pdf_dir=PDF_DIR, index_path=INDEX_PATH) -> gr.Blocks:
    # ikisi birlikte tek atamayla değişir; arama yarım güncellenmiş veri görmez
    library = {"data": (embeddings, chunks)}

    def library_update(lang: str):
        return gr.update(value=library_label(library["data"][1], lang))

    def remove(name: str, version: int, lang: str):
        current, current_chunks = library["data"]
        try:
            current, current_chunks, moved = remove_pdf(name, current, current_chunks, model_name,
                                                        pdf_dir, index_path)
        except OSError as error:  # dosya başka programda açık vb.
            raise gr.Error(TEXTS[lang]["remove_failed"].format(name, type(error).__name__))
        library["data"] = (current, current_chunks)
        message = TEXTS[lang]["removed" if moved else "removed_no_file"].format(
            name, moved.name if moved else "")
        # ekrandaki sonuçlar kaldırılan PDF'e işaret edebilir, temizlenir
        return (version + 1, library_update(lang), message,
                gr.Radio(choices=[], value=None), [], "", gr.update(value=None), "", None, "", None)

    def upload(files: list[str] | None, version: int, lang: str):
        if not files:
            gr.Warning(TEXTS[lang]["pick_first"])
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        messages = []
        for file in files:
            current, current_chunks = library["data"]
            current, current_chunks, (state, detail) = add_pdf(Path(file), model, model_name, current,
                                                               current_chunks, pdf_dir, index_path)
            if current is not None:
                current = current.to(model.device)
            library["data"] = (current, current_chunks)
            messages.append(f"- {Path(file).name}: {TEXTS[lang][state].format(detail)}")
        return "\n".join(messages), version + 1, library_update(lang), None

    def run_search(query: str, lang: str):
        embeddings, chunks = library["data"]
        if not query.strip() or not chunks:
            gr.Warning(TEXTS[lang]["add_first" if not chunks else "ask_first"])
            return (gr.skip(),) * 8  # eski sonuçlar ekranda kalır
        results = search(query.strip(), model, embeddings, chunks, k=DISPLAY_POOL)
        found = unique(visible(results))
        miss = None if found else results[0][0]  # hiç sonuç kalmadıysa en iyi ham skor
        # özet yalnızca güvenilir sonuçta: düşük skorda cümle seçmek yanıltıcı olur
        units = extract_answer(query.strip(), found, chunks, pdf_dir) if found and not is_low_confidence(found) else None
        return (result_list(found, 0, lang), found, *open_result(0, found, lang),
                notice(found, lang, miss), miss, summary_text(units, lang), units)

    def summary_text(units: list | None, lang: str) -> str:
        if units is None:
            return ""
        t = TEXTS[lang]
        if not units:
            return t["no_sentence"]
        escape = lambda text: re.sub(r"([\\`*_{}\[\]<>#+|~])", r"\\\1", text)  # PDF metni Markdown olarak yorumlanmasın
        # "1. Problemi yok say" gibi numarayla başlayan cümle "- 1." olarak iç içe numaralı liste olmasın
        unnumber = lambda text: re.sub(r"^(\d+)([.)])", r"\1\\\2", text)
        lines = [f"- {unnumber(escape(text))} *({escape(pdf)}, {t['page']} {page})*" for text, pdf, page in units]
        return t["summary_title"] + "\n\n" + "\n".join(lines)

    def notice(found: list, lang: str, miss: float | None) -> str:
        if miss is not None:
            return TEXTS[lang]["no_results"].format(miss, MIN_SCORE)
        if not is_low_confidence(found):
            return ""
        return TEXTS[lang]["low_confidence"].format(found[0][0], LOW_CONFIDENCE)

    def result_list(found: list, selected: int, lang: str):
        t = TEXTS[lang]
        if not found:
            return gr.Radio(choices=[], value=None, label=t["results"])
        choices = [(describe(i + 1, score, c, t["score"], t["page"]), i) for i, (score, c) in enumerate(found)]
        return gr.Radio(choices=choices, value=selected, label=t["results"])

    def open_result(i: int, found: list, lang: str):
        if not found:
            return "", None
        chunk = found[i][1]
        return read_text(chunk, pdf_dir, lang), render_pages(chunk, pdf_dir, lang)

    def change_language(lang: str, found: list, selected: int | None, miss: float | None, units: list | None):
        t = TEXTS[lang]
        if found:  # ekrandaki sonuçlar da yeni dile geçer, seçim korunur
            result_update = result_list(found, selected, lang)
            text_update, images = open_result(selected, found, lang)
            pages_update = gr.update(label=t["page_image"], value=images)
        else:
            result_update, text_update = gr.update(label=t["results"]), gr.skip()
            pages_update = gr.update(label=t["page_image"])
        return (library_update(lang), "", gr.update(label=t["add_pdf"]),
                gr.update(label=t["files"]), gr.update(value=t["add_button"]), "",
                gr.update(label=t["question"], placeholder=t["placeholder"]), gr.update(value=t["search"]),
                result_update, gr.update(label=t["page_text"]), text_update, pages_update,
                gr.update(value=t["close"]), notice(found, lang, miss), summary_text(units, lang))

    t = TEXTS["tr"]  # açılış dili
    with gr.Blocks(title="lecture-slide-search", analytics_enabled=False) as ui:
        found = gr.State([])  # her kullanıcının kendi son sonuçları: (skor, parça)
        miss = gr.State(None)  # son aramada eşik altında kalan en iyi skor; sonuç gösterildiyse None
        answer = gr.State(None)  # son aramanın özet cümleleri [(cümle, pdf, sayfa)]; özet çıkarılmadıysa None
        language = gr.Radio([("TR", "tr"), ("EN", "en")], value="tr", show_label=False,
                            container=False, elem_id="language")
        version = gr.State(0)  # kütüphane değişince PDF listesi yeniden çizilir
        library_button = gr.Button(library_label(chunks))
        # sayfanın önünde açılan pencere; konumu CSS veriyor
        with gr.Column(visible=False, elem_id="library-overlay") as overlay, gr.Column(elem_id="library-dialog"):
            close_button = gr.Button(t["close"], size="sm", elem_id="library-close")
            library_status = gr.Markdown()

            @gr.render(inputs=[version, language])
            def show_library(_version: int, lang: str):
                names = pdf_names(library["data"][1])
                if not names:
                    gr.Markdown(TEXTS[lang]["empty"])
                for name in names:
                    with gr.Row(equal_height=True, key=f"row-{name}"):
                        gr.HTML(html.escape(name), key=f"name-{name}")  # dosya adı HTML olarak yorumlanmaz
                        delete = gr.Button("✕", size="sm", scale=0, min_width=48, key=f"delete-{name}")
                    # ekleme ile aynı kuyruk: kütüphaneyi aynı anda iki işlem değiştiremez
                    delete.click(partial(remove, name), [version, language],
                                 [version, library_button, library_status, results, found, text, pages,
                                  warning, miss, summary, answer],
                                 concurrency_id="library", key=f"remove-{name}")

        library_button.click(lambda: gr.update(visible=True), None, overlay)
        close_button.click(lambda: (gr.update(visible=False), ""), None, [overlay, library_status])

        with gr.Accordion(t["add_pdf"], open=not chunks) as add_section:
            files = gr.File(label=t["files"], file_count="multiple", file_types=[".pdf"], type="filepath")
            add_button = gr.Button(t["add_button"])
            status = gr.Markdown()
        # shortcut: tüm kullanıcılar tek kütüphaneyi paylaşır;
        # uygulama başkalarına sunulacaksa kullanıcı başına ayrı index gerekir
        add_button.click(upload, [files, version, language], [status, version, library_button, files],
                         concurrency_id="library")
        ui.load(lambda: library_update("tr"), None, library_button)  # yenilemede güncel sayı
        query = gr.Textbox(label=t["question"], placeholder=t["placeholder"])
        button = gr.Button(t["search"], variant="primary")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                warning = gr.Markdown()  # düşük skor uyarısı
                summary = gr.Markdown()  # en çok cevap veren slayt cümleleri
                results = gr.Radio(label=t["results"], choices=[])
                with gr.Accordion(t["page_text"], open=False) as text_section:
                    text = gr.Textbox(show_label=False, lines=15, max_lines=25, interactive=False)
            with gr.Column(scale=3):
                pages = gr.Gallery(label=t["page_image"], columns=1, height=800, object_fit="contain")

        gr.on([button.click, query.submit], run_search, [query, language],
              [results, found, text, pages, warning, miss, summary, answer])
        # .input yalnızca kullanıcı tıklayınca tetiklenir; arama sonrası çift çizim olmaz
        results.input(open_result, [results, found, language], [text, pages])
        language.input(change_language, [language, found, results, miss, answer],
                       [library_button, library_status, add_section, files, add_button, status, query, button,
                        results, text_section, text, pages, close_button, warning, summary])
    return ui


if __name__ == "__main__":
    theme = gr.themes.Default(primary_hue="slate")  # varsayılan turuncu yerine sakin gri-mavi
    # yalnızca localhost, paylaşım linki yok
    build_ui(*load(allow_empty=True)).launch(theme=theme, css=CSS, head=HEAD, max_file_size="100mb")
