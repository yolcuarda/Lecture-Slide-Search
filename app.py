"""Gradio arayüzü: python app.py -> http://127.0.0.1:7860"""
import html
import re
from functools import partial
from pathlib import Path

import gradio as gr
import pymupdf

from answer import extract_answer, format_page_text  # format_page_text: testler bu adla da içe aktarır
from build_index import INDEX_PATH, MODEL_NAME, PDF_DIR, add_pdf, remove_pdf
from search import DISPLAY_POOL, describe, is_low_confidence, load, search, unique, visible

DPI = 110

COLORS = {
    "body_background_fill": ("#fafafa", "#141415"),
    "background_fill_primary": ("#ffffff", "#19191b"),
    "background_fill_secondary": ("#f4f4f5", "#0f0f10"),
    "block_background_fill": ("#ffffff", "#19191b"),
    "block_label_background_fill": ("#ffffff", "#19191b"),
    "input_background_fill": ("#f4f4f5", "#232325"),
    "body_text_color": ("#171717", "#ededed"),
    "body_text_color_subdued": ("#525252", "#a1a1a6"),
    "block_title_text_color": ("#525252", "#a1a1a6"),
    "block_label_text_color": ("#525252", "#a1a1a6"),
    "border_color_primary": ("rgba(23,23,23,.1)", "rgba(237,237,237,.1)"),
    "block_border_color": ("rgba(23,23,23,.08)", "rgba(237,237,237,.08)"),
    "input_border_color_focus": ("#8a6a00", "#e8c547"),
    "button_primary_background_fill": ("#171717", "#ededed"),
    "button_primary_background_fill_hover": ("#333333", "#ffffff"),
    "button_primary_text_color": ("#ffffff", "#141415"),
    "button_secondary_background_fill": ("#f4f4f5", "#232325"),
    "button_secondary_background_fill_hover": ("#e9e9eb", "#2d2d30"),
    "button_secondary_text_color": ("#171717", "#ededed"),
    "checkbox_label_background_fill": ("transparent", "transparent"),
    "checkbox_label_background_fill_selected": ("#f4f4f5", "#232325"),
    "checkbox_label_text_color_selected": ("#171717", "#ededed"),
    "checkbox_background_color_selected": ("#8a6a00", "#e8c547"),
    "checkbox_border_color_selected": ("#8a6a00", "#e8c547"),
}


def build_theme() -> gr.themes.Base:
    colors = {name: light for name, (light, _) in COLORS.items()}
    colors.update({f"{name}_dark": dark for name, (_, dark) in COLORS.items()})
    return gr.themes.Default(primary_hue="neutral", neutral_hue="neutral").set(
        block_radius="12px", input_radius="8px", button_large_radius="8px", button_small_radius="8px",
        block_shadow="none", block_title_text_weight="500", button_large_text_weight="500", **colors)


CSS = """
button:focus-visible, textarea:focus-visible, input[type=text]:focus-visible, label:has(input:focus-visible) {
  outline: 2px solid var(--input-border-color-focus) !important; outline-offset: -2px; }
#shelf button.secondary { border: 1px solid var(--border-color-primary); }
@media (min-width: 769px) { #shelf { max-width: 280px; } }
#language .wrap { justify-content: flex-end; padding: 1px; }  /* dil seçeneği sağ üstte */
@media (max-width: 768px) {
  #shelf, #search-button { flex-grow: 1 !important; width: 100%; }
  #language .wrap { justify-content: flex-start; }
}
#library-overlay { position: fixed; inset: 0; z-index: 1000; padding: 24px;
  background: rgba(0, 0, 0, .65); align-items: center; justify-content: center; }
#library-dialog { flex-grow: 0 !important; height: fit-content; width: min(640px, 100%);
  max-height: 80vh; overflow-y: auto; flex-wrap: nowrap; padding: 16px; border-radius: 12px;
  background: var(--body-background-fill); border: 1px solid var(--border-color-primary); }
#library-dialog > * { flex-shrink: 0; }
#library-close { align-self: flex-end; width: auto; }
#title { min-width: min(260px, 100%) !important; }
#title h1 { margin: 0; font-size: var(--text-xxl); }
button.confirm-remove { background: #b91c1c !important; color: white !important; }
.toast-wrap { top: auto !important; bottom: 16px; }  /* uyarı kutusu sağ üstteki dil seçeneğini kapatmasın */
"""
# pencere Esc tuşuyla da kapansın
HEAD = """<script>
document.addEventListener("keydown", (e) => {
  const dialog = document.querySelector("#library-dialog");
  if (!dialog?.getClientRects().length) return;
  if (e.key === "Escape") document.querySelector("#library-close")?.click();
  if (e.key !== "Tab") return;
  const items = [...dialog.querySelectorAll("button")];
  const next = items.indexOf(document.activeElement) + (e.shiftKey ? -1 : 1);
  e.preventDefault();
  items[(next + items.length) % items.length]?.focus();
});
document.addEventListener("click", (e) => {
  const confirm = e.target.closest("button.confirm-remove");
  if (confirm && !(performance.now() - confirm.dataset.shown > 700)) {
    e.preventDefault();
    e.stopImmediatePropagation();
  }
}, true);
let dialogOpen = false;
new MutationObserver(() => {
  const lang = document.querySelector("#language input:checked")?.value;
  if (lang && document.documentElement.lang !== lang) document.documentElement.lang = lang;
  const dialog = document.querySelector("#library-dialog");
  const open = !!dialog?.getClientRects().length;
  if (open) {
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", document.querySelector("#library-button")?.textContent.trim());
    dialog.querySelectorAll("button.remove-pdf").forEach((button) => {
      const name = button.closest(".row")?.querySelector(".pdf-name")?.textContent.trim();
      button.setAttribute("aria-label", `${button.textContent.trim()}: ${name}`);
    });
    const confirm = dialog.querySelector(".confirm-remove");
    if (confirm && !confirm.dataset.shown) {
      confirm.dataset.shown = performance.now();
      confirm.focus();
    } else if (!dialog.contains(document.activeElement)) {
      dialog.querySelector("#library-close")?.focus();
    }
  } else if (dialogOpen) {
    document.querySelector("#library-button")?.focus();
  }
  dialogOpen = open;
}).observe(document, { childList: true, subtree: true, attributes: true, attributeFilter: ["class", "style"] });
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
        "already_removed": "{} zaten kaldırılmış.",
        "close": "Kapat", "title": "Ders slaytlarında ara", "remove": "Kaldır", "confirm_remove": "Evet, kaldır",
        "confirm_hint": "{} aramadan çıkarılacak. Onaylamak için 'Evet, kaldır'a bas, vazgeçmek için pencereyi kapat.",
        "low_confidence": "**Bu sorunun cevabı slaytlarda olmayabilir.** En iyi sonuç bile zayıf eşleşiyor; "
                          "sayfayı kontrol et.",
        "summary_title": "**Cevabı en çok içeren slayt cümleleri:**",
        "no_sentence": "*Net bir cümle bulunamadı; aşağıdaki sayfalara bak.*",
        "no_results": "**Slaytlarda ilgili bir sonuç bulunamadı.** Soruyu slayttaki terimlerle yazmayı dene.",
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
        "already_removed": "{} was already removed.",
        "close": "Close", "title": "Search lecture slides", "remove": "Remove", "confirm_remove": "Yes, remove",
        "confirm_hint": "{} will be removed from search. Press 'Yes, remove' to confirm, or close this window to cancel.",
        "low_confidence": "**The answer may not be in the slides.** Even the best result is a weak match; "
                          "check the page.",
        "summary_title": "**Slide sentences that best answer the question:**",
        "no_sentence": "*No clear sentence found; see the pages below.*",
        "no_results": "**No relevant result found in the slides.** Try the terms used on the slides.",
    },
}

def escape_markdown(text: str) -> str:
    escaped = re.sub(r"([\\`*_{}\[\]<>#+|~])", r"\\\1", text)
    return re.sub(r"^(\d*)([.)-])", r"\1\\\2", escaped)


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

    def remove(name: str, listing: tuple, lang: str):
        current, current_chunks = library["data"]
        listed = name in pdf_names(current_chunks)
        try:
            current, current_chunks, moved = remove_pdf(name, current, current_chunks, model_name,
                                                        pdf_dir, index_path)
        except OSError as error:  # dosya başka programda açık vb.
            raise gr.Error(TEXTS[lang]["remove_failed"].format(name, type(error).__name__))
        library["data"] = (current, current_chunks)
        outcome = "removed" if moved else "removed_no_file" if listed else "already_removed"
        message = TEXTS[lang][outcome].format(escape_markdown(name), escape_markdown(moved.name) if moved else "")
        # ekrandaki sonuçlar kaldırılan PDF'e işaret edebilir, temizlenir
        return ((listing[0] + 1, None), library_update(lang), message,
                gr.Radio(choices=[], value=None), [], "", gr.update(value=None), "", None, "", None,
                gr.update(visible=False))

    def ask_remove(name: str, listing: tuple, lang: str):
        hint = "confirm_hint" if name in pdf_names(library["data"][1]) else "already_removed"
        return (listing[0], name), TEXTS[lang][hint].format(escape_markdown(name))

    def upload(files: list[str] | None, listing: tuple, lang: str):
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
            messages.append(f"- {escape_markdown(Path(file).name)}: {TEXTS[lang][state].format(detail)}")
        return "\n".join(messages), (listing[0] + 1, None), library_update(lang), None

    def run_search(query: str, lang: str):
        embeddings, chunks = library["data"]
        if not query.strip() or not chunks:
            gr.Warning(TEXTS[lang]["add_first" if not chunks else "ask_first"])
            return (gr.skip(),) * 9  # eski sonuçlar ekranda kalır
        results = search(query.strip(), model, embeddings, chunks, k=DISPLAY_POOL)
        found = unique(visible(results))
        miss = None if found else results[0][0]  # hiç sonuç kalmadıysa en iyi ham skor
        # özet yalnızca güvenilir sonuçta: düşük skorda cümle seçmek yanıltıcı olur
        units = extract_answer(query.strip(), found, chunks, pdf_dir) if found and not is_low_confidence(found) else None
        return (result_list(found, 0, lang), found, *open_result(0, found, lang),
                notice(found, lang, miss), miss, summary_text(units, lang), units, gr.update(visible=bool(found)))

    def summary_text(units: list | None, lang: str) -> str:
        if units is None:
            return ""
        t = TEXTS[lang]
        if not units:
            return t["no_sentence"]
        lines = [f"- {escape_markdown(text)} *({escape_markdown(pdf)}, {t['page']} {page})*"
                 for text, pdf, page in units]
        return t["summary_title"] + "\n\n" + "\n".join(lines)

    def notice(found: list, lang: str, miss: float | None) -> str:
        if miss is not None:
            return TEXTS[lang]["no_results"]
        return TEXTS[lang]["low_confidence"] if is_low_confidence(found) else ""

    def result_list(found: list, selected: int, lang: str):
        t = TEXTS[lang]
        if not found:
            return gr.Radio(choices=[], value=None, label=t["results"])
        choices = [(describe(i + 1, score, c, t["score"], t["page"], digits=2), i)
                   for i, (score, c) in enumerate(found)]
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
                gr.update(value=t["close"]), notice(found, lang, miss), summary_text(units, lang), f"# {t['title']}")

    t = TEXTS["tr"]  # açılış dili
    with gr.Blocks(title="lecture-slide-search", analytics_enabled=False) as ui:
        found = gr.State([])  # her kullanıcının kendi son sonuçları: (skor, parça)
        miss = gr.State(None)  # son aramada eşik altında kalan en iyi skor; sonuç gösterildiyse None
        answer = gr.State(None)  # son aramanın özet cümleleri [(cümle, pdf, sayfa)]; özet çıkarılmadıysa None
        with gr.Row(equal_height=True):
            title = gr.Markdown(f"# {t['title']}", elem_id="title")
            language = gr.Radio([("TR", "tr"), ("EN", "en")], value="tr", show_label=False,
                                container=False, elem_id="language", scale=0, min_width=160)
        listing = gr.State((0, None))  # kütüphane değişince PDF listesi yeniden çizilir
        # sayfanın önünde açılan pencere; konumu CSS veriyor
        with gr.Column(visible=False, elem_id="library-overlay") as overlay, gr.Column(elem_id="library-dialog"):
            close_button = gr.Button(t["close"], size="sm", elem_id="library-close")
            library_status = gr.Markdown()

            @gr.render(inputs=[listing, language])
            def show_library(state: tuple, lang: str):
                waiting = state[1]
                names = pdf_names(library["data"][1])
                if not names:
                    gr.Markdown(TEXTS[lang]["empty"])
                for name in names:
                    with gr.Row(equal_height=True, key=f"row-{name}"):
                        gr.HTML(html.escape(name), elem_classes="pdf-name", key=f"name-{name}")  # dosya adı HTML olarak yorumlanmaz
                        if name != waiting:
                            ask = gr.Button(TEXTS[lang]["remove"], size="sm", scale=0, min_width=110,
                                            elem_classes="remove-pdf", key=f"delete-{lang}-{name}")
                            ask.click(partial(ask_remove, name), [listing, language], [listing, library_status],
                                      key=f"ask-{name}")
                            continue
                        delete = gr.Button(TEXTS[lang]["confirm_remove"], variant="stop", size="sm", scale=0,
                                           min_width=110, elem_classes=["remove-pdf", "confirm-remove"],
                                           key=f"confirm-{lang}-{name}")
                    # ekleme ile aynı kuyruk: kütüphaneyi aynı anda iki işlem değiştiremez
                    delete.click(partial(remove, name), [listing, language],
                                 [listing, library_button, library_status, results, found, text, pages,
                                  warning, miss, summary, answer, result_area],
                                 concurrency_id="library", key=f"remove-{name}")

        with gr.Row():
            with gr.Column(scale=0, min_width=280, elem_id="shelf"):
                library_button = gr.Button(library_label(chunks), elem_id="library-button")
                with gr.Accordion(t["add_pdf"], open=not chunks) as add_section:
                    files = gr.File(label=t["files"], file_count="multiple", file_types=[".pdf"], type="filepath")
                    add_button = gr.Button(t["add_button"])
                    status = gr.Markdown()
            with gr.Column(min_width=320):
                with gr.Row(equal_height=True):
                    query = gr.Textbox(label=t["question"], placeholder=t["placeholder"], show_label=False,
                                       container=False, scale=5, min_width=240)
                    button = gr.Button(t["search"], variant="primary", scale=0, min_width=120,
                                       elem_id="search-button")
        library_button.click(lambda: gr.update(visible=True), None, overlay)
        close_button.click(lambda state: (gr.update(visible=False), "", (state[0], None)), listing,
                           [overlay, library_status, listing])
        # shortcut: tüm kullanıcılar tek kütüphaneyi paylaşır;
        # uygulama başkalarına sunulacaksa kullanıcı başına ayrı index gerekir
        add_button.click(upload, [files, listing, language], [status, listing, library_button, files],
                         concurrency_id="library")
        ui.load(lambda: library_update("tr"), None, library_button)  # yenilemede güncel sayı
        warning = gr.Markdown()  # düşük skor uyarısı
        with gr.Row(visible=False) as result_area:
            with gr.Column(scale=1, min_width=300):
                summary = gr.Markdown()  # en çok cevap veren slayt cümleleri
                results = gr.Radio(label=t["results"], choices=[])
                with gr.Accordion(t["page_text"], open=False) as text_section:
                    text = gr.Textbox(show_label=False, lines=15, max_lines=25, interactive=False)
            with gr.Column(scale=3, min_width=560):
                pages = gr.Gallery(label=t["page_image"], columns=1, height=800, object_fit="contain")

        gr.on([button.click, query.submit], run_search, [query, language],
              [results, found, text, pages, warning, miss, summary, answer, result_area])
        # .input yalnızca kullanıcı tıklayınca tetiklenir; arama sonrası çift çizim olmaz
        results.input(open_result, [results, found, language], [text, pages])
        language.input(change_language, [language, found, results, miss, answer],
                       [library_button, library_status, add_section, files, add_button, status, query, button,
                        results, text_section, text, pages, close_button, warning, summary, title])
    return ui


if __name__ == "__main__":
    # yalnızca localhost, paylaşım linki yok
    build_ui(*load(allow_empty=True)).launch(theme=build_theme(), css=CSS, head=HEAD, max_file_size="100mb",
                                                footer_links=[])
