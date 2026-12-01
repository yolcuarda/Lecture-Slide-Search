# ders-rag

Ders slaytlarında (PDF) soruyla arama yapan küçük bir uygulama. Soruyu yazınca en ilgili 5 sonucu skor, PDF adı ve sayfa numarasıyla gösterir; arayüzde sayfanın görüntüsü de gelir.

Bu sürüm yalnızca **retrieval** (ilgili metni bulma) yapar. LLM ile cevap üretmez.

## Kurulum

Windows ve Python 3.11 ile denendi. Komutlar proje klasöründe, PowerShell'de çalıştırılır.

```powershell
py -3.11 -m venv .venv
```

NVIDIA GPU varsa önce CUDA'lı `torch` kurulur:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

GPU bulunamazsa kod CPU'ya geçer (CPU'da denenmedi). Model ilk çalıştırmada Hugging Face'ten iner (yaklaşık 1.1 GB).

## Kullanım

### Arayüz

```powershell
.\.venv\Scripts\python.exe app.py
```

Tarayıcıda `http://127.0.0.1:7860` adresini aç.

- **PDF yükleme:** "PDF ekle" bölümünden bir veya birkaç dosya seç, "Ekle ve indeksle" butonuna bas. Yalnızca yeni dosya embed edilir. Dosya `pdfs/` klasörüne, parçaları `index.pt` dosyasına yazılır. Hiç PDF ve index yokken de uygulama açılır.
- Zaten ekli, aynı adlı ama farklı içerikli, bozuk veya metni çıkmayan dosyalar eklenmez; nedeni ekranda yazar. Dosya başına sınır 100 MB.
- **Dil seçeneği:** Sağ üstteki TR/EN yalnızca arayüz yazılarını değiştirir, aramayı etkilemez. Sayfa yenilenince Türkçeye döner. Dosya yükleme kutusunun kendi yazıları Gradio'dan gelir ve bu seçeneğe bağlı değildir.
- **Sonuçlar:** Bir sonuca tıklayınca sayfa görüntüsü değişir. "Sayfa metni" bölümü açılınca metin okunabilir ve kopyalanabilir.

### Klasörden toplu indeksleme

PDF'leri `pdfs/` klasörüne koy (alt klasörler taranmaz):

```powershell
.\.venv\Scripts\python.exe build_index.py
```

Bu komut index'i klasördeki bütün PDF'lerden yeniden oluşturur.

**PDF silme:** Arayüzde silme yok. Dosyayı `pdfs/` klasöründen sil ve `build_index.py`'yi yeniden çalıştır. Son PDF'i siliyorsan `index.pt` dosyasını da sil. Ardından açık olan uygulamayı yeniden başlat.

### Komut satırından arama

Bu komut için önce index oluşmuş olmalı.

```powershell
.\.venv\Scripts\python.exe search.py "Semafor nedir?"
```

Soru vermeden çalıştırırsan art arda soru sorabilirsin.

## Nasıl çalışıyor

1. **Metin:** PyMuPDF her sayfanın metnini çıkarır.
2. **Chunking:** Her sayfa bir parçadır. 50 kelimeden kısa sayfalar komşu sayfayla birleşir. Modelin 512 token sınırını aşan parçalar bölünür.
3. **Embedding:** `intfloat/multilingual-e5-base` her parçayı 768 boyutlu bir vektöre çevirir (`passage: ` ön ekiyle; soruda `query: `). Sonuçlar `torch.save` ile `index.pt` dosyasına yazılır.
4. **Arama:** Vektörler normalize olduğu için dot product, cosine similarity'ye eşittir. Skorlar sıralanır, ilk 5 sonuç gösterilir. Bölünmüş bir sayfa listede bir kez yer alır.

Her soru bütün parçalarla karşılaştırılır: skor hesabı `O(N·d)`, sıralama `O(N log N)` (N: parça sayısı, d: 768).

Model çok dillidir: Türkçe dışındaki kaynaklar ve farklı dilde sorular da kullanılabilir. Ölçüm yalnızca Türkçe sorularla yapıldı.

## Ölçüm

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

`eval_set.json` içindeki 24 soruyla, 11 PDF'lik kütüphanede alınan sonuç:

| Hit@1 | Hit@5 | MRR |
|---|---|---|
| 0.58 | 0.83 | 0.71 |

- **Hit@1 / Hit@5:** Doğru sayfayı içeren bir sonucun 1. sırada / ilk 5'te olduğu soruların oranı. **MRR:** İlk doğru sonucun sıra numarasının tersinin ortalaması.
- Test seti belirli ders PDF'lerine göre yazıldı ve bu PDF'ler repoda yok. Kendi slaytların için soruları ve sayfa numaralarını değiştirmelisin.
- Sayılar muhtemelen iyimser: set küçük, soruların çoğu slaytlar okunduktan sonra yazıldı ve çok sayfalı parçalar daha kolay isabet alır.

## Testler

Testler gerçek modeli yüklemez.

```powershell
Get-ChildItem test_*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.Name }
```

## Bilinen sınırlamalar

- OCR yok: taranmış veya görsel olarak duran yazılar aranmaz.
- Skor bir doğruluk yüzdesi değildir. Konu dışı sorular da yüksek skor alabilir ve ilgili sayfa olmasa bile sonuç döner.
- Kelimeler boşluklardan sayıldığı için Çince ve Japonca gibi dillerde parçalama düzgün çalışmaz.
- Alt yazı temizliği ve sembol çevirileri geliştirmede kullanılan slaytlara özeldir.
- Formül, tablo ve şekil içeren sayfalarda metin dağınık olabilir; sayfa görüntüsüne bak.
- Uygulama yerel kullanım içindir. Tek ortak kütüphane vardır; başkalarına sunulacaksa kullanıcı başına ayrı index gerekir.
- PDF'ler ve `index.pt` (slayt metnini içerir) `.gitignore` ile repo dışında tutulur.
