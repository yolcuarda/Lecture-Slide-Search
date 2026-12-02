# ders-rag

Ders slaytlarında (PDF) soruyla arama yapan küçük bir uygulama. Soruyu yazınca en ilgili 5 sonucu skor, PDF adı ve sayfa numarasıyla gösterir; arayüzde sayfanın görüntüsü de gelir.

Bu sürüm **retrieval** (ilgili metni bulma) yapar ve bulunan sayfalardan soruya en çok cevap veren **slayt cümlelerini** seçip kaynağıyla gösterir (özet çıkarma). Dil modeli (LLM) yoktur: cümleleri kendisi yazmaz, yalnızca slayttakileri seçer, bu yüzden uydurma riski yoktur.

![Örnek sonuç: özet cümleleri ve sayfa listesi](assets/demo-sonuc.png)

*Cevabı olmayan sorularda uygulama susar:*

![Cevap yok mesajı](assets/demo-sonuc-yok.png)

## Öne çıkanlar

- **Hybrid arama + reranker:** anlam benzerliği ve kelime eşleşmesi (BM25) ile aday bulunur, bir cross-encoder (soruyla parçayı birlikte okuyan model) yeniden sıralar.
- **"Cevap yok" diyebilir:** Slaytlarda olmayan sorularda sonuç göstermez ya da uyarı verir; eşikler cevaplı ve cevapsız sorularla ölçülerek seçildi.
- **Türkçe karakter olmadan yazılan sorulara dayanıklı:** "kilitlenmeler nasil cozulur" gibi sorular slayt kelime dağarcığına bakılarak düzeltilir.
- **Her karar ölçülmüş:** 75 soruluk değerlendirme seti, güven aralıklı sonuçlar ve elenen fikirleri de içeren [deney günlüğü](#tasarım-kararları-deney-günlüğü).
- **PDF yükleme/kaldırma, TR/EN arayüz, sayfa görüntüsü** ve slayt cümlelerinden **özet çıkarma**.

## Sonuçlar

75 soruda, 11 PDF'lik kütüphanede; köşeli parantez içinde %95 güven aralığı:

| Soru grubu | Soru | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| hepsi | 75 | 0.71 [0.60–0.80] | 0.92 [0.84–0.96] | 0.79 [0.71–0.86] |
| zor (slayt terimlerinden uzak) | 19 | 0.53 [0.32–0.73] | 0.68 [0.46–0.85] | 0.59 [0.38–0.78] |
| en (İngilizce) | 24 | 0.83 [0.64–0.93] | 1.00 [0.86–1.00] | 0.90 [0.81–0.98] |

Hit@5: doğru sayfa ilk 5 sonuçta mı. Ayrıntılar, metrik açıklamaları ve **bu sayıların sınırları** aşağıdaki [Ölçüm](#ölçüm) bölümünde. Kısa uyarı: sorular küçük bir sette toplandı ve eşikler aynı sorularla seçildi, bu yüzden sayılar iyimser olabilir; bağımsız bir test seti ayrıca toplanmalı.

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
- **Özet:** Sonuçların üstünde "Cevabı en çok içeren slayt cümleleri" (en fazla 3 cümle, PDF adı ve sayfa numarasıyla) görünür. Net bir cümle bulunamazsa ya da sonucun skoru düşükse (uyarı çıkıyorsa) özet gösterilmez veya "Net bir cümle bulunamadı" yazar.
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
4. **Arama (hybrid + reranker):** Önce aday bulunur: (a) Anlam benzerliği (vektörler normalize olduğu için dot product, cosine similarity'ye eşittir) ve (b) kelime eşleşmesi (BM25; kelimelerin ilk 5 harfi köke yakın kabul edilir, Türkçe ekler için kaba bir yöntem) %65 / %35 birleştirilir, ilk 30 aday alınır. Sonra **reranker** (`BAAI/bge-reranker-v2-m3`, soruyla parçayı birlikte okuyan ikinci bir model) bu 30 adayı yeniden sıralar ve her birine 0–1 arası bir olasılık skoru verir. İlk 5 sonuç gösterilir; ekranda ve eşiklerde bu reranker skoru kullanılır. Bölünmüş bir sayfa listede bir kez yer alır.

5. **Özet çıkarma (`answer.py`):** İlk 3 sonucun sayfaları PDF'ten tekrar okunur ve madde madde / cümle cümle birimlere bölünür (slayt işaretleri atılır, 40 karakterden kısa parçalar başlık sayılıp elenir). Reranker her birimi, bulunduğu sayfanın başlığıyla birlikte soruyla okuyup puanlar; puanı 0'ın (olasılık 0.5) üstünde olan en iyi 3 birim, okuma sırasıyla gösterilir. Başlıkla okutmak gerekti: "Bu zaman dolduğunda işlem kesilir" cümlesi tek başına hangi konudan olduğunu söylemiyor.

Her soru bütün parçalarla karşılaştırılır: anlam skoru `O(N·d)`, BM25 her aramada parça metinlerinden yeniden hesaplanır (`O(toplam kelime)`), sıralama `O(N log N)`; reranker her soruda 30 adayı okur (GPU'da yaklaşık 0.2 saniye, yarım hassasiyetle). N parça sayısı, d: 768. Kütüphane on binlerce parçaya çıkarsa BM25 önbelleğe alınmalı.

Modeller çok dillidir: Türkçe dışındaki kaynaklar ve farklı dilde sorular da kullanılabilir (İngilizce sorularla ölçüldü, diğer diller ölçülmedi).

## Ölçüm

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

`eval_set.json` içindeki 67 soruyla, 11 PDF'lik kütüphanede alınan sonuç. Sorular üç gruptur: `temel` (slayt terimlerine yakın), `zor` (slayt terimlerini kullanmayan, birkaç sayfaya yayılan veya İngilizce sorular) ve `en` (`temel` grubunun İngilizce çevirileri, aynı doğru sayfalarla).

| Grup | Soru | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| temel | 24 | 0.83 [0.64–0.93] | 1.00 [0.86–1.00] | 0.90 [0.80–0.98] |
| zor | 19 | 0.53 [0.32–0.73] | 0.68 [0.46–0.85] | 0.59 [0.38–0.78] |
| en | 24 | 0.83 [0.64–0.93] | 1.00 [0.86–1.00] | 0.90 [0.81–0.98] |
| benim (`eval_own.txt`) | 8 | 0.38 [0.14–0.69] | 1.00 [0.68–1.00] | 0.61 [0.41–0.84] |
| hepsi | 75 | 0.71 [0.60–0.80] | 0.92 [0.84–0.96] | 0.79 [0.71–0.86] |

**Metrikler:**
- **Hit@1 / Hit@5:** Doğru sayfayı içeren bir sonucun 1. sırada / ilk 5'te olduğu soruların oranı.
- **MRR (Mean Reciprocal Rank):** Doğru sayfa kaçıncı sıradaysa `1 / sıra` puan (1. sıra 1, 2. sıra 0.5, 5. sıra 0.2, hiç yoksa 0) ve bunların ortalaması. Doğru sonuç ne kadar yukarıdaysa o kadar yüksek.
- **Güven aralığı:** "Başka sorularla ölçseydik sonuç ne kadar değişirdi?" sorusunun cevabı. Hit@1 ve Hit@5 evet/hayır olduğu için **Wilson aralığı** (küçük sette ve tümü doğruyken de makul), MRR kesirli olduğu için **bootstrap** (sorular geri konarak 2000 kez yeniden çekilir, ortadaki %95) kullanılır. İki yöntemin aralıkları çakışıyorsa aradaki fark şans olabilir; `evaluate.py` aralıkları kendisi yazar.
- **Aralıkların sınırı:** Yalnızca "soru seçimi şansa bağlı" belirsizliğini ölçer; soruları yazanın yanlılığını ve eşiklerin aynı sorularla seçilmesinin iyimserliğini düzeltmez. Bunun için bağımsız, ayarda hiç kullanılmamış bir test seti gerekir.

`benim` grubu, Türkçe karakter kullanmadan ve slayt kelimelerine bakmadan yazılmış gerçek soruları içerir; bu yüzden diğer gruplardan daha zor çıkar (çoğu "neden var", "nasıl oluyor" gibi geniş sorular). 8 soruda tek soru 12 puan oynatır, bu satırı çok ciddiye alma.

`hepsi` satırı aynı sayfaları iki dilde saydığı için `temel` kadar iyimser olabilir. `zor` grubunda reranker kazanç sağlamadı (reranker yalnızca adayları yeniden sıralar, doğru sayfa aday listesinde yoksa getiremez).

Setler küçük (tek soru 1.5–4 puan oynatır) ve eşikler/ağırlıklar aynı sorularla seçildi; aşağıdaki kazançları kesin sayma. Tasarım adımları ve elenenler: aşağıdaki bölüm.

### Bağımsız test seti (holdout)

Sınıf arkadaşlarından toplanan 50 sorudan cevabı slaytlarda bulunan 45'i (`eval_holdout.txt`, yazım düzeltilmeden) tek seferlik ölçüldü. Cevap sayfaları slayt metninden elle bulundu, arama sonucuna bakılmadı; sayfa seçimi ölçümden önce commit'lendi. Ölçümden sonra eşik, ağırlık veya kod değiştirilmedi.

| Grup | Soru | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| holdout | 45 | 0.73 [0.59–0.84] | 0.93 [0.82–0.98] | 0.83 [0.74–0.91] |
| ayarlama seti (hepsi) | 75 | 0.71 [0.60–0.80] | 0.92 [0.84–0.96] | 0.79 [0.71–0.86] |

Fark (+0.02 / +0.01 / +0.04) güven aralıkları içinde, yani gürültüden ayırt edilemez. Hit@5'te kaçan 3 soru: iş parçacıklarının paylaştığı kaynaklar (cevap metinsiz bir şekil slaytında), Client-Server ve P2P ölçeklenebilirliği, UDP'nin neden tercih edildiği. Bu soruların hiçbiri ayar için kullanılmadı.

**Sınırlar:**
- Sayfa seçimi çoğu soruda 2-3 sayfa verdiği (ders notları cevabı birkaç sayfaya yayıyor) için isabet iyimser olabilir.
- Set küçük: 45 soruda Hit@5 alt sınırı 0.82; tek soru 2 puandan fazla oynatır.
- Cevap sayfalarını sistemi geliştiren kişi seçti; bağımsız bir ikinci etiketleme yapılmadı.
- Kalan 5 soru slaytlarda cevabı bulunamadığı için bu ölçüme girmedi.

## Tasarım kararları (deney günlüğü)

Her adımda aynı soru setiyle ölçüp tek değişiklik yaptım. Sayılar Hit@1 / Hit@5 / MRR. Set 43 sorudan (`temel` + `zor`) 67 soruya büyüdü (`en` eklendi), bu yüzden ilk satırlar 43 soruyla, son satır 67 soruyla.

1. **Başlangıç: yalnız bi-encoder.** Soru ve parça `multilingual-e5-base` ile ayrı ayrı vektöre çevrilip cosine similarity ile karşılaştırıldı. `temel` 0.58 / 0.83 / 0.71, `zor` 0.42 / 0.53 / 0.48. Skorlar dar bir aralığa sıkışıyordu: cevaplı sorular 0.78–0.89, cevabı slaytlarda olmayan sorular 0.74–0.82. "Cevap yok" demek için güvenilir bir eşik bulunamadı.
2. **Metin temizliği** (sembol kodları, "Slayt 34" gibi işaretler): 43 soruda Hit@1 0.51 → 0.60, Hit@5 0.70 → 0.72. Küçük ama ucuz.
3. **Birleştirme eşiği 50 → 30 kelime:** Hit@1 0.60 → 0.65, MRR 0.67 → 0.70. 80 ve 120 kelime daha yüksek Hit@5 verdi ama parçalar 2–3 sayfa kapsayıp ölçümü şişirdiği için **elendi**.
4. **Hybrid arama (BM25 + anlam, ağırlık 0.35):** `zor` sorularda Hit@5 0.53 → 0.68, 43 soruda Hit@5 0.74 → 0.84; Hit@1 hafif düştü (0.65 → 0.63). 7 varyant denendi, ağırlık seçimi kesin değil.
5. **Skor sorunu ve geçici çözümler:** Cevabı olmayan soruda bile 5 sonuç dönüyordu. Eşik denendi (anlam skoru 0.80 / 0.82), ama İngilizce sorular aynı slaytlara ortalama 0.06 düşük skor aldığı için doğru sonuçlar gizleniyordu. Sorguya göre normalleştirme (z-skor) **işe yaramadı** ve elendi; dile göre eşik kaydırma (−0.04) geçici bir yama olarak eklendi, sonra kaldırıldı.
6. **Cross-encoder (reranker) kararı.** Bi-encoder soru ve parçayı ayrı kodladığı için "konuları benziyor mu?" sorusunu cevaplıyor, "bu parça soruyu cevaplıyor mu?" sorusunu değil; skor aralığı dar kalıyor ve dile bağımlı. Cross-encoder soruyla parçayı birlikte okuyup doğrudan ilgililik puanı verir. İlk 20 aday üzerinde `BAAI/bge-reranker-v2-m3` denendi (diğer aday `mmarco-mMiniLM`, eğitim dilleri arasında Türkçe olduğunu doğrulayamadığım için denenmedi): 67 soruda Hit@1 0.57 → **0.75**, Hit@5 0.88 → 0.90, MRR 0.70 → 0.81; İngilizce sorularda Hit@1 0.46 → 0.83. Cevaplı/cevapsız ayrımı (AUC) Türkçe 0.98 ve İngilizce 0.93'ten her ikisinde 0.99'a çıktı ve skor dilden bağımsız çalıştı, bu yüzden dil yaması silindi. Sıra birleştirme (RRF) ile birlikte kullanmak reranker'ı tek başına kullanmaktan daha kötüydü. **Bedeller:** ek 2.3 GB model, soru başına yaklaşık yarım saniye (GPU, fp16), bir `zor` sorunun sırası kötüleşti (1 → 9).
7. **Reranker'ın çözmediği:** `zor` sorularda Hit@5 hiç değişmedi (0.68). Reranker yalnızca aday listesini yeniden sıralar; doğru sayfa aday listesinde yoksa getiremez (aday sayısı sonradan 20'den 30'a çıkarıldı, adım 9).
8. **Türkçe karakter olmadan yazılan sorular.** İlk gerçek kullanıcı soruları ("Kilitlenmeler nasil cozulur?") Türkçe karakter içermiyordu ve doğru sayfa reranker'dan 0.020 skor aldı (doğru yazımda 0.813); 0.02 gizleme eşiğine takıldığı için gizlenebiliyordu. Denenenler: (a) reranker'a verilen slayt metnini de ASCII'ye çevirmek, **elendi**: soruda Türkçe karakter olmaması İngilizce soruları da "ASCII" saydığı için doğru yazım setini kötüleştirdi (Hit@1 0.75 → 0.67); (b) BM25'te her iki tarafı ASCII'ye katlamak, **alındı**: kayıpsız (doğru yazımda değişim yok, ASCII sorularda Hit@1 0.57 → 0.65); (c) soruyu, slaytlardaki kelime dağarcığına bakarak Türkçe karakterlerle geri yazmak ("cozulur" → "çözülür"), **alındı**: sorudan İngilizce işlev kelimeleri ("is", "the" vb.) çıkarsa dokunulmaz, çünkü ilk denemede "What is" → "What iş" oldu. Sonuç: senin 8 sorunda MRR 0.55 → 0.62, ASCII yazılan 40 Türkçe soruda Hit@1 0.57 → 0.62 ve uyarı alan 12 → 5; ama bu 40 soruda Hit@5 0.80 → 0.75 (2 soru), yani kazanç mütevazı ve gürültü payı büyük.
9. **Aday üretimi darboğaz mıydı?** Hayır. Reranker'sız aday aşamasının recall'u: doğru sayfa ilk 20 adayda %93, ilk 30'da %96 (`zor` grubunda %79 ve %84). Aday sayısı 20/30/50/80/120 denendi: 30 adayda temel Hit@5 0.96 → 1.00 (1 soru), 50–120 aday ek kazanç vermedi (bazı sorular iyileşti ama daha çok rakip yüzünden başka sorular kötüleşti). Reranker hızlı olduğu için 30 aday seçildi (+70 ms). Kalan `zor` kayıplar (doğru sayfa 54. ve 79. sırada kalanlar) kelime uyuşmazlığı: "thread" yerine slaytta "iş parçacığı", "sistem tıkandı" yerine "kilitlenme". **Elenen fikir:** slaytlarda parantez içinde verilen İngilizce–Türkçe terim çiftlerini otomatik çıkarıp soruyu genişletmek; çıkan çiftler gürültülüydü ("process ↔ yönetimi işlem"), elle sözlük yazmak ise ölçtüğüm sorulara göre ayarlama olurdu. Bu tür sorular için bir sonraki gerçek adım, soruyu yeniden yazabilen/açabilen bir dil modeli (LLM) olurdu.
10. **Cevap üretme: LLM yerine özet çıkarma.** Üç seçenek değerlendirildi: yerel küçük model (Ollama; 8 GB ekran kartı belleğini embedding ve reranker ile paylaşırdı, Türkçe kalitesi orta, ek kurulum), bulut API (en iyi kalite ama soru ve slayt metni dışarı gider, ücretli) ve modelsiz özet çıkarma. **Modelsiz seçildi:** indirme yok, ücretsiz, uydurma riski yok, ama akıcı cevap yazmaz. Cümle seçimi mevcut reranker ile yapıldı. Başlık bağlamı olmadan kaynak sayfa doğruluğu %58–65'ti, başlıkla %69–78'e çıktı. Eşik 0 seçildi (aynı 75 cevaplı + 32 cevapsız soruyla). Projedeki kodla ölçüm: özet cevaplı soruların %60'ında (45/75) çıkıyor; çıkanlarda ilk cümlenin sayfası %84 (38/45), herhangi bir cümlenin sayfası %96 (43/45) doğru; cevapsız 32 sorunun hiçbirinde çıkmıyor. **Sınır:** cevabı birkaç maddeye yayılan "nasıl çalışır" soruları (ör. "Round robin zamanlama nasıl çalışır?") için çoğunlukla "net cümle bulunamadı" der, tek cümleyle cevaplanabilen tanım/neden sorularında iyi çalışır. İlk sürümde slayt işaretleri ("Slayt – 101") özete sızıyordu ve "1." numarası ayrı cümle sanılıyordu; ikisi de düzeltildi.

- Kendi sorularını `eval_own.txt` dosyasına `Soru | PDF adı: sayfalar` biçiminde ekleyebilirsin (biçim dosyanın başında anlatılır). `evaluate.py` bunları da çalıştırır ve sonucunu ayrıca yazar.
- Test seti belirli ders PDF'lerine göre yazıldı ve bu PDF'ler repoda yok. Kendi slaytların için soruları ve sayfa numaralarını değiştirmelisin.
- Sorular slaytlar okunduktan sonra yazıldı. Set küçük (1 soru ≈ 2–4 puan) ve çok sayfalı parçalar daha kolay isabet alır. `zor` grubundaki bazı sorular belirsiz olabilir; soruları sonuca bakarak değiştirmedim.

## Testler

Testler gerçek modeli yüklemez.

```powershell
Get-ChildItem test_*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.Name }
```

## Bilinen sınırlamalar

- OCR yok: taranmış veya görsel olarak duran yazılar aranmaz.
- Skor bir doğruluk yüzdesi değil, reranker'ın ilgililik tahminidir. Arayüz ve komut satırı iki eşik uygular (`search.py`): skoru **0.02'nin altındaki sonuçlar gizlenir** (hiçbiri kalmazsa "ilgili sonuç bulunamadı" yazar), birinci sonuç **0.08'in altındaysa** "cevap slaytlarda olmayabilir" uyarısı çıkar. Bu yüzden 5'ten az sonuç görebilirsin. Başka bir PDF'teki aynı slayt (ör. `ders6`/`ders7` kopyaları) ekranda tekrar gösterilmez: yalnızca arayüzde ve komut satırında, kelime kümesi %90 örtüşen düşük skorlu kopya elenir (`search.unique`); `evaluate.py` ham sonucu kullanır, ölçüm değişmez. Eşikler `calibrate.py` ile (`eval_set.json`, `eval_none.txt`) dile göre ayrı ölçülür ve reranker skoru dilden bağımsız çalışır (cevaplı/cevapsız ayrımı AUC 0.99, hem Türkçe hem İngilizce). Ölçüm: Türkçede 40 cevaplı sorunun 1'i gizlenir, 4'ü uyarı alır; 20 cevapsızdan 18'inde liste boşalır, 20'si uyarı alır. İngilizcede 27 cevaplı sorunun 1'i gizlenir, 2'si uyarı alır; 12 cevapsızdan 10'unda liste boşalır, 12'si uyarı alır. Eşikler aynı sorularla seçildi, set küçük. `evaluate.py` ve `calibrate.py` bu kesimden etkilenmez, ham sonucu kullanır. Kütüphane veya model değişirse eşikleri `calibrate.py` ile yeniden kontrol et.
- Özet bir cevap metni değil, slayttan seçilmiş cümlelerdir: cümleler birbirinden kopuk olabilir, kısa maddeler tek başına anlam taşımayabilir ve cevabı birkaç maddeye yayılan sorularda çoğunlukla "net cümle bulunamadı" çıkar. Doğru yer her zaman sayfa görüntüsüdür.
- Reranker her soruda 30 aday okuduğu için arama biraz yavaşlar (GPU'da reranker yaklaşık 0.2 saniye, tüm arama yarım saniye civarı). CPU'da çok daha yavaş olur ve denenmedi.
- Kelimeler boşluklardan sayıldığı için Çince ve Japonca gibi dillerde parçalama düzgün çalışmaz.
- Türkçe karakter olmadan yazılan sorular ("cozulur") slaytlardaki kelime dağarcığına bakılarak düzeltilir; yalnızca slaytlarda geçen kelimeler düzelir ve nadiren yanlış düzeltme olabilir. Yine de karakterleri doğru yazmak biraz daha iyi sonuç verir.
- Alt yazı temizliği ve sembol çevirileri geliştirmede kullanılan slaytlara özeldir.
- Formül, tablo ve şekil içeren sayfalarda metin dağınık olabilir; sayfa görüntüsüne bak.
- Uygulama yerel kullanım içindir. Tek ortak kütüphane vardır; başkalarına sunulacaksa kullanıcı başına ayrı index gerekir.
- PDF'ler ve `index.pt` (slayt metnini içerir) `.gitignore` ile repo dışında tutulur.
