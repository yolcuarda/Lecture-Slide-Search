"""Özet çıkarma: bulunan sayfalardan soruya en çok cevap veren slayt cümlelerini seçer (dil modeli yok)."""
import re
from pathlib import Path

import pymupdf
import torch

from build_index import BULLETS, FOOTER, NOISE, PDF_DIR, SYMBOLS
from search import get_reranker, restore_turkish

SUMMARY_SOURCES = 3  # ilk kaç sonuçtan cümle aranır
SUMMARY_SENTENCES = 3  # en fazla kaç cümle gösterilir
# Reranker logit'i; bunun altındaki cümle gösterilmez. Ölçüm (75 cevaplı, 32 cevapsız soru): 0'da cevaplı soruların
# %60'ında özet çıkıyor, ilk cümlenin sayfası %78 doğru; cevapsız sorularda 1/32. shortcut: aynı sorularla seçildi.
MIN_SENTENCE_SCORE = 0.0
BULLET_MARKS = "•◦▸"
MIN_SENTENCE_CHARS = 40


def format_page_text(raw: str) -> str:
    """Yalnızca ekran için: satırları korur, tek kalan madde işaretini alttaki satırla birleştirir."""
    lines, bullet = [], ""
    for line in FOOTER.sub("", raw).translate(BULLETS | SYMBOLS).splitlines():
        line = line.strip()
        if line in set(BULLET_MARKS):
            bullet = line
        elif line:
            if bullet:
                line = f"{bullet} {line}"
            elif line[0] in BULLET_MARKS:
                line = f"{line[0]} {line[1:].lstrip()}"
            lines.append("   " + line if line[0] in "◦▸" else line)  # alt maddeler içeride
            bullet = ""
    return "\n".join(lines)


TURKISH_ORPHANS = set("çğışöüÇĞŞÖÜİ")


def is_garbled(text: str) -> bool:
    """Bazı slaytların PDF metninde Türkçe harfler kopuk çıkar ("ç ğ c ğ Paket ana t"): tek başına duran ç/ğ/ş... harfi
    ya da tek harflik kelimelerin çokluğu (bozuk formül) özet için güvenilmez. 3437 cümlenin 46'sı (%1.3) bu yüzden elenir.
    shortcut: eşik (%30, en az 10 kelime) birkaç örneğe bakılarak seçildi; kısa bozuk cümleler elenmeyebilir."""
    words = text.split()
    singles = sum(len(w) == 1 and w.isalpha() for w in words)
    return any(w in TURKISH_ORPHANS for w in words) or (len(words) >= 10 and singles / len(words) >= 0.3)


def is_heading(text: str) -> bool:
    """Tek başına başlık satırı ("Kalıcı Olmayan HTTP (Non-Persistent HTTP)", "2. İstek-Cevap Etkileşimi"): en çok 12 kelime,
    kelimelerin %70'i büyük harf/rakamla başlar, noktalama ile bitmez, ":" içermez ("Terim: tanım" cümleleri kalır).
    3391 cümlenin 77'si (%2.3) bu yüzden elenir; örneklenenlerin çoğu gerçek başlıktı, 2-3 tanesi "RTT: 2 saniye" gibi veri satırıydı
    (bu yüzden ":" içerenler korunur). Başlık + gövde birleşik satırlar bu kurala girmez (çoğu "Terim: tanım").
    shortcut: Türkçe başlık yazımına göre kural, sayfa düzeni farklı slaytlarda yanlış eleyebilir."""
    words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    capitalized = sum(w.lstrip("(\"'“").upper()[:1] == w.lstrip("(\"'“")[:1] for w in words)
    return (len(text.split()) <= 12 and bool(words) and capitalized / len(words) >= 0.7
            and text[-1] not in ".!?:;" and ":" not in text)


def is_heading_line(text: str) -> bool:
    """Sayfadaki tek bir satır başlık mı: kısa başlık biçimi ya da "Ders Notu:" / "Konu Başlığı:" etiketli satır."""
    return is_heading(text) or text.startswith(("Ders Notu:", "Konu Başlığı:"))


def page_units(raw: str) -> tuple[str, list[str]]:
    """(başlık, birimler): her madde bir birim, devam satırları eklenir; ilk maddeden önceki kısa satır başlıktır."""
    units, current, title, seen_bullet = [], "", "", False
    for line in format_page_text(raw).splitlines():
        text = line.strip()
        if text[:1] in BULLET_MARKS:
            if not seen_bullet and current and len(current) < 90:
                title = current
            elif current:
                units.append(current)
            seen_bullet, current = True, text[1:].strip()
        elif is_heading_line(text) and (not current or current[-1] in ".!?:)"):
            # Başlık satırı paragrafı böler ve metne karışmaz; ilk başlık sayfa başlığı olur (reranker bağlamı için)
            if current and not title and not seen_bullet and not units and len(current) < 90:
                title = current  # başlıktan önceki kısa satır sayfa başlığıdır
            elif current:
                units.append(current)
            current = ""
            if not seen_bullet and not units:
                title = f"{title} {text}".strip() if title else text
        else:
            current = f"{current} {text}".strip()
    if current:
        units.append(current)
    sentences = []
    for unit in units:  # uzun paragrafları (madde işaretsiz metinler) cümlelere böl; "1." gibi numaralarda bölünmez
        unit = " ".join(NOISE.sub("", unit).split())  # "Slayt – 101", "Bölüm 03 – Taşıma Katmanı" gibi işaretleri at
        sentences += re.split(r"(?<=[^\d\s][.!?])\s+", unit) if len(unit) > 300 else [unit]
    return title, [s for s in sentences if len(s) >= MIN_SENTENCE_CHARS and not is_garbled(s) and not is_heading(s)]  # kısa parçalar çoğunlukla başlık/gündem satırıdır


def extract_answer(query: str, results: list[tuple[float, dict]], chunks: list[dict],
                   pdf_dir: Path = PDF_DIR) -> list[tuple[str, str, int]]:
    """İlk SUMMARY_SOURCES sonuçtaki cümleleri sayfa başlığıyla birlikte reranker'a okutur ve en iyilerini
    [(cümle, pdf, sayfa)] olarak okuma sırasıyla döndürür. Hiçbiri MIN_SENTENCE_SCORE'u geçmezse boş liste."""
    query = restore_turkish(query, chunks)
    candidates, seen = [], set()
    for _, chunk in results[:SUMMARY_SOURCES]:
        path = pdf_dir / chunk["pdf"]
        if not path.exists():
            continue
        with pymupdf.open(path) as doc:
            for page in range(chunk["first_page"], chunk["last_page"] + 1):
                title, units = page_units(doc[page - 1].get_text())
                for unit in units:
                    if unit not in seen:  # aynı slayt iki PDF'te olabilir (ders6/ders7)
                        seen.add(unit)
                        candidates.append((unit, title, chunk["pdf"], page))
    if not candidates:
        return []
    # başlıkla birlikte okutulur: "Bu zaman dolduğunda işlem kesilir" tek başına hangi konudan olduğunu söylemez
    pairs = [(query, f"{title}. {unit}" if title else unit) for unit, title, _, _ in candidates]
    scores = get_reranker().predict(pairs, batch_size=16, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    best = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))[:SUMMARY_SENTENCES]
    return [(candidates[i][0], candidates[i][2], candidates[i][3]) for i in sorted(best)
            if float(scores[i]) >= MIN_SENTENCE_SCORE]
