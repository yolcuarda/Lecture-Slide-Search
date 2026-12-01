"""Gradio arayüzü: python app.py -> http://127.0.0.1:7860"""
import gradio as gr
import pymupdf

from build_index import PDF_DIR
from search import describe, load, search

DPI = 110


def render_pages(chunk: dict, pdf_dir=PDF_DIR) -> list:
    """Parçanın kapsadığı sayfaları (görsel, altyazı) listesi olarak döndürür."""
    path = pdf_dir / chunk["pdf"]
    if not path.exists():
        raise gr.Error(f"{chunk['pdf']} pdfs/ klasöründe yok; build_index.py'yi tekrar çalıştır.")
    with pymupdf.open(path) as doc:
        return [(doc[n - 1].get_pixmap(dpi=DPI).pil_image(), f"sayfa {n}")
                for n in range(chunk["first_page"], chunk["last_page"] + 1)]


def build_ui(model, embeddings, chunks) -> gr.Blocks:
    def run_search(query: str):
        if not query.strip():
            gr.Warning("Önce bir soru yaz.")
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()  # eski sonuçlar ekranda kalır
        results = search(query.strip(), model, embeddings, chunks)
        choices = [(describe(rank, score, c), rank - 1) for rank, (score, c) in enumerate(results, start=1)]
        found = [c for _, c in results]
        return gr.Radio(choices=choices, value=0), found, *open_result(0, found)

    def open_result(i: int, found: list[dict]):
        return found[i]["text"], render_pages(found[i])

    with gr.Blocks(title="ders-rag", analytics_enabled=False) as ui:
        found = gr.State([])  # her kullanıcının kendi son sonuçları
        query = gr.Textbox(label="Soru", placeholder="Örn: Semafor nedir?")
        button = gr.Button("Ara", variant="primary")
        with gr.Row():
            with gr.Column():
                results = gr.Radio(label="Sonuçlar", choices=[])
                text = gr.Textbox(label="Parça metni", lines=10, max_lines=20, interactive=False)
            pages = gr.Gallery(label="Sayfa görüntüsü", columns=1, height=700, object_fit="contain")

        gr.on([button.click, query.submit], run_search, query, [results, found, text, pages])
        # .input yalnızca kullanıcı tıklayınca tetiklenir; arama sonrası çift çizim olmaz
        results.input(open_result, [results, found], [text, pages])
    return ui


if __name__ == "__main__":
    build_ui(*load()).launch()  # yalnızca localhost, paylaşım linki yok
