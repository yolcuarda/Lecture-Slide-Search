# ders-rag

Ders slaytlarında (PDF) soruyla arama yapan küçük bir uygulama. Soruyu yazınca en ilgili 5 sayfayı skor, PDF adı ve sayfa görüntüsüyle gösterir; ayrıca bulunan sayfalardan soruya en çok cevap veren **slayt cümlelerini** seçip kaynağıyla sunar.

Dil modeli (LLM) yok: cümleleri kendisi yazmaz, yalnızca slayttakileri seçer, bu yüzden uydurma riski yoktur.

![Örnek sonuç: özet cümleleri ve sayfa listesi](assets/demo-sonuc.png)

*Cevabı olmayan sorularda uygulama susar:*

![Cevap yok mesajı](assets/demo-sonuc-yok.png)

## Ne yapar

- **Hybrid arama + reranker:** anlam benzerliği ve kelime eşleşmesi (BM25) ile 30 aday bulunur, soruyla parçayı birlikte okuyan bir cross-encoder yeniden sıralar.
- **"Cevap yok" diyebilir:** skor düşükse sonucu gizler ya da uyarı verir; eşikler cevaplı ve cevapsız sorularla ölçülerek seçildi.
- **Türkçe karakter olmadan yazılan sorulara dayanıklı:** "kilitlenmeler nasil cozulur" slayt kelimelerine bakılarak düzeltilir.
- **PDF yükleme/kaldırma, TR/EN arayüz.**

## Sonuçlar

Doğru sayfanın ilk 5 sonuçta olma oranı (Hit@5), köşeli parantez %95 güven aralığı:

| Set | Soru | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| Ayarlama seti (hepsi) | 75 | 0.71 [0.60–0.80] | 0.92 [0.84–0.96] | 0.79 [0.71–0.86] |
| zor (slayt terimlerinden uzak) | 19 | 0.53 [0.32–0.73] | 0.68 [0.46–0.85] | 0.59 [0.38–0.78] |
| **Bağımsız test (holdout)** | 45 | 0.73 [0.59–0.84] | 0.93 [0.82–0.98] | 0.83 [0.74–0.91] |

Holdout, ayarda hiç kullanılmayan, sınıf arkadaşlarından toplanmış sorulardır; tek seferlik ölçüldü ve sonra hiçbir şey değiştirilmedi. Ayarlama setiyle fark güven aralıkları içinde.

**Sınırlar:** setler küçük; holdout'ta cevap sayfaları 2-3 sayfa olarak seçildiği için isabet iyimser olabilir; cevap sayfalarını kod asistanı slayt metninden buldu, ikinci bir etiketleme yok. Metrik tanımları, yöntem ve tüm sayılar: [DESIGN.md](DESIGN.md#ölçüm).

## Kurulum

Windows ve Python 3.11 ile denendi (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

İkinci satır NVIDIA GPU içindir; GPU yoksa atla (CPU'da çalışır ama denenmedi). İlk çalıştırmada iki model Hugging Face'ten iner: `intfloat/multilingual-e5-base` (~1.1 GB) ve `BAAI/bge-reranker-v2-m3` (~2.3 GB), ikisi de Apache-2.0.

## Kullanım

```powershell
.\.venv\Scripts\python.exe app.py
```

Tarayıcıda `http://127.0.0.1:7860` adresini aç. "PDF ekle" ile slayt yükle (yalnızca yeni dosya indekslenir), ✕ ile kaldır (dosya silinmez, `pdfs/removed/` altına taşınır).

PDF'leri `pdfs/` klasörüne koyup toplu indekslemek için:

```powershell
.\.venv\Scripts\python.exe build_index.py
```

Komut satırından arama:

```powershell
.\.venv\Scripts\python.exe search.py "Semafor nedir?"
```

Kendi sorularını `eval_own.txt` dosyasına `Soru | PDF adı: sayfalar` biçiminde ekleyip `.\.venv\Scripts\python.exe evaluate.py` ile ölçebilirsin.

## Nasıl çalışıyor

1. **Metin ve parçalama:** PyMuPDF sayfa metnini çıkarır, tekrar eden alt yazılar ve slayt işaretleri silinir. Her sayfa bir parçadır; 30 kelimeden kısa sayfalar komşuyla birleşir.
2. **Embedding:** `multilingual-e5-base` her parçayı vektöre çevirir, `index.pt` dosyasına kaydedilir.
3. **Arama:** Anlam benzerliği (%65) ve BM25 (%35) birleştirilip ilk 30 aday alınır; `bge-reranker-v2-m3` bunları yeniden sıralar. Skoru 0.02'nin altındaki sonuçlar gizlenir, ilk sonuç 0.08'in altındaysa uyarı çıkar. Başka PDF'teki aynı slayt (kopya) tekrar gösterilmez.
4. **Özet:** İlk 3 sonucun sayfaları cümlelere bölünür; bozuk metin ve başlık satırları atılır; reranker cümleleri soruyla okuyup en iyi 3'ünü seçer.

Ayrıntılar ve her adımın ölçümü: [DESIGN.md](DESIGN.md).

## Testler

Testler gerçek modeli yüklemez:

```powershell
Get-ChildItem test_*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.Name }
```

## Bilinen sınırlamalar

- OCR yok: taranmış veya görsel olarak duran yazılar (şekil slaytları) aranmaz.
- Skor bir doğruluk yüzdesi değil, reranker'ın ilgililik tahminidir; cevapsız sorularda her zaman susmaz (küçük bir denemede 5 cevapsız sorudan 2'si gizlendi, 2'sinde uyarı çıktı, 1'inde uyarısız sonuç geldi).
- Özet bir cevap metni değil, slayttan seçilmiş cümlelerdir; birkaç maddeye yayılan sorularda çoğunlukla "net cümle bulunamadı" der. Doğru yer her zaman sayfa görüntüsüdür.
- Slayt kelimelerinden uzak sorular ("thread" yerine slaytta "iş parçacığı") zayıf kalır (`zor` grubu Hit@5 0.68); gerçek çözüm soruyu yeniden yazabilen bir LLM olurdu.
- Reranker her soruda 30 aday okur (GPU'da arama yarım saniye civarı).
- Uygulama yerel kullanım içindir; tek ortak kütüphane vardır. PDF'ler ve `index.pt` (slayt metni) `.gitignore` ile repo dışındadır, kendi slaytların için soru setini değiştirmen gerekir.

Tüm sınırlamalar, eşik ölçümleri ve deney günlüğü (elenen fikirler dahil): [DESIGN.md](DESIGN.md).

## Geliştirme

Bu proje bir kod asistanıyla birlikte geliştirildi. İskelet fikir benden: neyin ölçüleceğine, hangi yöntemin elendiğine ve LLM yerine özet çıkarma tercihine ben karar verdim. Kod yazımı, deney betikleri ve README taslağı gibi işlerde asistandan yardım aldım. Ölçümlerin hepsi kendi makinemde çalıştırıldı.
