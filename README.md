# lecture-slide-search

A small app for question-based search over course slides (PDF). You type a question and it shows the 5 most relevant pages with score, PDF name and a page image. It also picks the **slide sentences** that best answer the question from the retrieved pages and shows them with their source.

There is no language model (LLM): the app does not write sentences, it only selects what is already on the slides, so it cannot make things up. The slides and queries are in Turkish; the UI is available in Turkish and English.

![Example result: summary sentences and page list](assets/demo-result.png)

*When the question has no answer in the slides, the app stays silent:*

![No-answer message](assets/demo-no-answer.png)

*Demo screenshots use an English paper, [Ragas (Es et al., arXiv:2309.15217, CC BY 4.0)](https://arxiv.org/abs/2309.15217), as the indexed document; the app works the same way on Turkish slides.*

## What it does

- **Hybrid search + reranker:** 30 candidates are found with semantic similarity and keyword matching (BM25), then a cross-encoder that reads the question and the chunk together re-ranks them.
- **Can say "no answer":** if the score is low, results are hidden or a warning is shown; the thresholds were chosen by measuring on answerable and unanswerable questions.
- **Robust to Turkish text typed without Turkish characters:** "kilitlenmeler nasil cozulur" is corrected by looking at the words in the slides.
- **PDF upload/removal, TR/EN interface.**

## Results

Share of questions where the correct page is in the top 5 results (Hit@5), 95% confidence interval in brackets:

| Set | Questions | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| Tuning set (all) | 75 | 0.71 [0.60–0.80] | 0.92 [0.84–0.96] | 0.79 [0.71–0.86] |
| hard (far from slide wording) | 19 | 0.53 [0.32–0.73] | 0.68 [0.46–0.85] | 0.59 [0.38–0.78] |
| **Independent test (holdout)** | 45 | 0.73 [0.59–0.84] | 0.93 [0.82–0.98] | 0.83 [0.74–0.91] |

The holdout consists of questions collected from classmates that were never used for tuning; it was measured once, and no setting or ranking step was changed because of it. Later commits changed how results are displayed and summarized, and fixed the handling of Turkish typed without Turkish characters; that fix does not alter the text of any holdout question. The difference from the tuning set is within the confidence intervals.

**Limitations:** the sets are small; the holdout answers are 2-3 pages per question, so hit rates may be optimistic; I labeled 40 of the 45 holdout questions myself without seeing the pages the coding assistant had found (20+20, two rounds), while the reference pages were originally found by the assistant from the slide text. Page numbers differed by one page in many questions, so I do not report a numeric agreement rate. Metric definitions, method and all numbers: [DESIGN.md](DESIGN.md#ölçüm) (Turkish).

## Installation

Tested on Windows with Python 3.11 (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The second line is for NVIDIA GPUs; skip it if you have none (it runs on CPU but I did not test that). On first run two models are downloaded from Hugging Face: `intfloat/multilingual-e5-base` (~1.1 GB) and `BAAI/bge-reranker-v2-m3` (~2.3 GB), both Apache-2.0.

## Quick try

Try it without your own slides, using an English paper bundled in `examples/` ([Ragas, Es et al., arXiv:2309.15217](https://arxiv.org/abs/2309.15217), CC BY 4.0, 8 pages):

```powershell
mkdir pdfs
copy examples\ragas.pdf pdfs\
.\.venv\Scripts\python.exe build_index.py
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860`, switch the interface to **EN** (top right) and ask, for example, *"How does Ragas measure faithfulness?"* (finds page 5) or *"How do I fine-tune a model with LoRA?"* (not in the paper, so the app says no relevant result is found).

## Usage

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860` in a browser. Use "PDF ekle" to upload slides (only new files are indexed) and, in the PDF list, "Kaldır" (then confirm) to remove one (the file is not deleted, it is moved to `pdfs/removed/`).

To bulk-index PDFs placed in the `pdfs/` folder:

```powershell
.\.venv\Scripts\python.exe build_index.py
```

Search from the command line:

```powershell
.\.venv\Scripts\python.exe search.py "Semafor nedir?"
```

You can add your own questions to `eval_own.txt` as `Question | PDF name: pages` and measure them with `.\.venv\Scripts\python.exe evaluate.py`. The holdout set is only measured with `evaluate.py --holdout`, so it is not seen while tuning.

## How it works

1. **Text and chunking:** PyMuPDF extracts page text; repeated footers and slide markers are removed. Each page is a chunk; pages shorter than 30 words are merged with a neighbor.
2. **Embedding:** `multilingual-e5-base` turns each chunk into a vector, saved to `index.pt`.
3. **Search:** semantic similarity (65%) and BM25 (35%) are combined and the top 30 candidates are taken; `bge-reranker-v2-m3` re-ranks them. Results scoring below 0.02 are hidden, and a warning is shown if the top result is below 0.08. The same slide in another PDF (a duplicate) is not shown twice.
4. **Summary:** pages of the top 3 results are split into sentences; garbled text and heading lines are dropped; the reranker reads the sentences against the question and picks the best 3.

Details and measurements for each step: [DESIGN.md](DESIGN.md) (Turkish).

## Tests

Tests do not load the real models:

```powershell
Get-ChildItem test_*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.Name }
```

`test_ui.py` drives the PDF removal dialog in a headless browser; it needs Node 22+ and Edge or Chrome, and is skipped without them.

## Known limitations

- No OCR: text that is scanned or embedded in images (figure slides) is not searchable.
- The score is not an accuracy percentage, it is the reranker's relevance estimate; it does not always stay silent on unanswerable questions (in a small trial, 2 of 5 unanswerable questions were hidden, 2 got a warning, 1 returned a result without a warning).
- The summary is a selection of slide sentences, not an answer text; for questions spread across several bullets it usually says "no clear sentence found". The page image is always the reliable place to look.
- Questions far from the slide wording (the slides say "iş parçacığı" where the user types "thread") do worse (`hard` group Hit@5 0.68); the real fix would be an LLM that can rewrite the query.
- The reranker reads 30 candidates for every query (about half a second per search on GPU).
- The app is meant for local use with a single shared library. PDFs and `index.pt` (slide text) are excluded from the repo via `.gitignore`, so you need to change the question set for your own slides.

All limitations, threshold measurements and the experiment log (including discarded ideas): [DESIGN.md](DESIGN.md) (Turkish).

## License

MIT, see [LICENSE](LICENSE). The demo screenshots show a CC BY 4.0 paper (see above); course slides and the model weights have their own licenses.
