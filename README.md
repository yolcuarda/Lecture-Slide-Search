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

GPU bulunamazsa kod CPU'ya geçer (CPU'da denenmedi). İki model ilk çalıştırmada Hugging Face'ten iner: embedding modeli (yaklaşık 1.1 GB) ve reranker (`BAAI/bge-reranker-v2-m3`, yaklaşık 2.3 GB). İkisi de Apache-2.0 lisanslı. İnternet yoksa ve reranker daha önce inmediyse uygulama başlarken hata verir.

## Kullanım

### Arayüz

```powershell
.\.venv\Scripts\python.exe app.py
```

Tarayıcıda `http://127.0.0.1:7860` adresini aç.

- **PDF yükleme:** "PDF ekle" bölümünden bir veya birkaç dosya seç, "Ekle ve indeksle" butonuna bas. Yalnızca yeni dosya embed edilir. Dosya `pdfs/` klasörüne, parçaları `index.pt` dosyasına yazılır. Hiç PDF ve index yokken de uygulama açılır.
- Zaten ekli, aynı adlı ama farklı içerikli, bozuk veya metni çıkmayan dosyalar eklenmez; nedeni ekranda yazar. Dosya başına sınır 100 MB.
- **PDF kaldırma:** "Aranan PDF'ler" başlığını aç ve dosyanın yanındaki ✕ butonuna bas (onay sorulmaz). Parçaları index'ten çıkar; dosya silinmez, `pdfs/removed/` klasörüne taşınır. Geri almak için o dosyayı tekrar yükle.
- **Dil seçeneği:** Sağ üstteki TR/EN yalnızca arayüz yazılarını değiştirir, aramayı etkilemez. Sayfa yenilenince Türkçeye döner. Dosya yükleme kutusunun kendi yazıları Gradio'dan gelir ve bu seçeneğe bağlı değildir.
- **Sonuçlar:** Bir sonuca tıklayınca sayfa görüntüsü değişir. "Sayfa metni" bölümü açılınca metin okunabilir ve kopyalanabilir.

### Klasörden toplu indeksleme

PDF'leri `pdfs/` klasörüne koy (alt klasörler taranmaz):

```powershell
.\.venv\Scripts\python.exe build_index.py
```

Bu komut index'i klasördeki bütün PDF'lerden yeniden oluşturur.

`pdfs/removed/` içindeki dosyalar taranmaz. Bu komutu uygulama açıkken çalıştırdıysan uygulamayı yeniden başlat.

### Komut satırından arama

Bu komut için önce index oluşmuş olmalı.

```powershell
.\.venv\Scripts\python.exe search.py "Semafor nedir?"
```

Soru vermeden çalıştırırsan art arda soru sorabilirsin.

## Nasıl çalışıyor

1. **Metin:** PyMuPDF her sayfanın metnini çıkarır. Aramaya girmeden önce tekrar eden alt yazılar ve slayt işaretleri ("Slayt 34", "Introduction: 1-31" gibi) silinir, sembol fontlarının madde işaretleri atılır (ekranda ise madde işaretleri gösterilir).
2. **Chunking:** Her sayfa bir parçadır. 30 kelimeden kısa sayfalar komşu sayfayla birleşir (0, 20, 30, 50, 80 ve 120 denendi; 80 ve üstü parçalar 2 sayfa kapsayıp ölçümü şişirdiği için seçilmedi). Modelin 512 token sınırını aşan parçalar bölünür.
3. **Embedding:** `intfloat/multilingual-e5-base` her parçayı 768 boyutlu bir vektöre çevirir (`passage: ` ön ekiyle; soruda `query: `). Sonuçlar `torch.save` ile `index.pt` dosyasına yazılır.
4. **Arama (hybrid + reranker):** Önce aday bulunur: (a) Anlam benzerliği (vektörler normalize olduğu için dot product, cosine similarity'ye eşittir) ve (b) kelime eşleşmesi (BM25; kelimelerin ilk 5 harfi köke yakın kabul edilir, Türkçe ekler için kaba bir yöntem) %65 / %35 birleştirilir, ilk 20 aday alınır. Sonra **reranker** (`BAAI/bge-reranker-v2-m3`, soruyla parçayı birlikte okuyan ikinci bir model) bu 20 adayı yeniden sıralar ve her birine 0–1 arası bir olasılık skoru verir. İlk 5 sonuç gösterilir; ekranda ve eşiklerde bu reranker skoru kullanılır. Bölünmüş bir sayfa listede bir kez yer alır.

Her soru bütün parçalarla karşılaştırılır: anlam skoru `O(N·d)`, BM25 her aramada parça metinlerinden yeniden hesaplanır (`O(toplam kelime)`), sıralama `O(N log N)`; reranker her soruda 20 adayı okur (GPU'da yaklaşık 0.3–0.5 saniye, yarım hassasiyetle). N parça sayısı, d: 768. Kütüphane on binlerce parçaya çıkarsa BM25 önbelleğe alınmalı.

Modeller çok dillidir: Türkçe dışındaki kaynaklar ve farklı dilde sorular da kullanılabilir (İngilizce sorularla ölçüldü, diğer diller ölçülmedi).

## Ölçüm

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

`eval_set.json` içindeki 67 soruyla, 11 PDF'lik kütüphanede alınan sonuç. Sorular üç gruptur: `temel` (slayt terimlerine yakın), `zor` (slayt terimlerini kullanmayan, birkaç sayfaya yayılan veya İngilizce sorular) ve `en` (`temel` grubunun İngilizce çevirileri, aynı doğru sayfalarla).

| Grup | Soru | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| temel | 24 | 0.83 | 0.96 | 0.89 |
| zor | 19 | 0.53 | 0.68 | 0.60 |
| en | 24 | 0.83 | 1.00 | 0.90 |
| hepsi | 67 | 0.75 | 0.90 | 0.81 |

`hepsi` satırı aynı sayfaları iki dilde saydığı için `temel` kadar iyimser olabilir. `zor` grubunda reranker kazanç sağlamadı (reranker yalnızca adayları yeniden sıralar, doğru sayfa aday listesinde yoksa getiremez).

Geçmiş: ilk sürüm (yalnız anlam araması, 43 soru) temel 0.58 / 0.83 / 0.71 ve zor 0.42 / 0.53 / 0.48 idi. Sırayla şunlar eklendi: metin temizliği, birleştirme eşiği (50 → 30), hybrid arama (BM25) ve reranker. Hybrid, zor sorularda Hit@5'i 0.53'ten 0.68'e çıkardı; reranker ise 1. sıra isabetini artırdı (hepsi için Hit@1 0.57 → 0.75, MRR 0.70 → 0.81; İngilizce sorularda Hit@1 0.46 → 0.83). BM25 ağırlığı (0.35) aynı sorular üzerinde 7 varyant denenerek seçildi; reranker'da 20 aday kullanıldı (30'da ölçüm değişmedi). Setler küçük olduğu için bu kazançları kesin sayma; reranker bir `zor` sorunun sırasını kötüleştirdi (1 → 9).

- Kendi sorularını `eval_own.txt` dosyasına `Soru | PDF adı: sayfalar` biçiminde ekleyebilirsin (biçim dosyanın başında anlatılır). `evaluate.py` bunları da çalıştırır ve sonucunu ayrıca yazar.
- **Hit@1 / Hit@5:** Doğru sayfayı içeren bir sonucun 1. sırada / ilk 5'te olduğu soruların oranı. **MRR:** İlk doğru sonucun sıra numarasının tersinin ortalaması.
- Test seti belirli ders PDF'lerine göre yazıldı ve bu PDF'ler repoda yok. Kendi slaytların için soruları ve sayfa numaralarını değiştirmelisin.
- Sorular slaytlar okunduktan sonra yazıldı. Set küçük (1 soru ≈ 2–4 puan) ve çok sayfalı parçalar daha kolay isabet alır. `zor` grubundaki bazı sorular belirsiz olabilir; soruları sonuca bakarak değiştirmedim.

## Testler

Testler gerçek modeli yüklemez.

```powershell
Get-ChildItem test_*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.Name }
```

## Bilinen sınırlamalar

- OCR yok: taranmış veya görsel olarak duran yazılar aranmaz.
- Skor bir doğruluk yüzdesi değil, reranker'ın ilgililik tahminidir. Arayüz ve komut satırı iki eşik uygular (`search.py`): skoru **0.02'nin altındaki sonuçlar gizlenir** (hiçbiri kalmazsa "ilgili sonuç bulunamadı" yazar), birinci sonuç **0.08'in altındaysa** "cevap slaytlarda olmayabilir" uyarısı çıkar. Bu yüzden 5'ten az sonuç görebilirsin. Eşikler `calibrate.py` ile (`eval_set.json`, `eval_none.txt`) dile göre ayrı ölçülür ve reranker skoru dilden bağımsız çalışır (cevaplı/cevapsız ayrımı AUC 0.99, hem Türkçe hem İngilizce). Ölçüm: Türkçede 40 cevaplı sorunun 1'i gizlenir, 4'ü uyarı alır; 20 cevapsızdan 18'inde liste boşalır, 20'si uyarı alır. İngilizcede 27 cevaplı sorunun 1'i gizlenir, 2'si uyarı alır; 12 cevapsızdan 10'unda liste boşalır, 12'si uyarı alır. Eşikler aynı sorularla seçildi, set küçük. `evaluate.py` ve `calibrate.py` bu kesimden etkilenmez, ham sonucu kullanır. Kütüphane veya model değişirse eşikleri `calibrate.py` ile yeniden kontrol et.
- Reranker her soruda 20 aday okuduğu için arama biraz yavaşlar (GPU'da yaklaşık yarım saniye). CPU'da çok daha yavaş olur ve denenmedi.
- Kelimeler boşluklardan sayıldığı için Çince ve Japonca gibi dillerde parçalama düzgün çalışmaz.
- Alt yazı temizliği ve sembol çevirileri geliştirmede kullanılan slaytlara özeldir.
- Formül, tablo ve şekil içeren sayfalarda metin dağınık olabilir; sayfa görüntüsüne bak.
- Uygulama yerel kullanım içindir. Tek ortak kütüphane vardır; başkalarına sunulacaksa kullanıcı başına ayrı index gerekir.
- PDF'ler ve `index.pt` (slayt metnini içerir) `.gitignore` ile repo dışında tutulur.
