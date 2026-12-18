# Ölçüm Sınırlılıkları ve Açıklanması Gereken Bulgular

Raporun **Methodology** (sınırlılıklar) ve **Discussion** bölümlerine girecek notlardır.
Deney sonuçları değiştirilmemiştir; aşağıdakiler mevcut CSV'lerden ve koddan çıkarılmıştır.
"Hipotez" olarak işaretlenenler ölçülmemiştir, raporda da olası açıklama olarak sunulmalıdır.

## Donanım / yazılım (föy bunların raporda yazılmasını istiyor)
`results/final_enerji.csv` ve `requirements.txt` dosyalarından:
- MacBook Air, Apple M2 (8 çekirdek CPU, entegre GPU), 8 GB birleşik bellek, macOS 15.3.2 (arm64)
- Python 3.13.7, PyTorch 2.15.0 (MPS backend), torchvision 0.29.2, scikit-learn 1.9.1, CodeCarbon 3.3.3, psutil 7.2.2
- Ayrı (NVIDIA) GPU yok → VRAM/NVML ölçümü yapılamadı; föy bunun açıkça belirtilmesini istiyor.
- Deney ayarları: Adam (lr = 0,001), batch 32, 15 epoch, en iyi doğrulama epoch'unun ağırlıkları test edildi; 45.000 / 5.000 stratified train/val bölmesi (sabit seed 42), test = resmi 10.000; seed'ler 42–46; normalizasyon dışında augmentation yok.

## 1. Enerji (CodeCarbon) — GPU enerjisi ölçülmedi
- Tüm 90 kayıtta `gpu_count = 0`, `gpu_power = 0`. CodeCarbon Apple MPS GPU'sunu görmüyor.
- `tracking_mode = process`. CPU gücü süreç CPU kullanımına göre tahmin ediliyor (eğitimde ort. 3,8 W, tahminde 10,6 W). RAM gücü sabit 3 W varsayımı.
- Sonuç: Raporlanan enerji = **CPU + RAM tahmini**. GPU'da yapılan asıl hesap dahil değil. Değerler göreli karşılaştırma için kullanılabilir, mutlak sistem enerjisi olarak sunulmamalı.
- Enerji, süreyi yakından izliyor (E ≈ P_ort · T, föydeki formül). Bu nedenle enerji farkları büyük ölçüde süre farklarından geliyor.
- CO₂ değerleri, Türkiye şebeke yoğunluğu (`country_iso_code = TUR`) ile enerjiden türetilmiş; bağımsız bir ölçüm değil.

## 2. MPS bellek ≠ toplam GPU belleği
- `torch.mps.current_allocated_memory()` yalnızca PyTorch'un ayırdığı tensörleri gösteriyor. `driver_allocated_memory` sürücü havuzunu (43–70 MB) gösteriyor. Apple Silicon'da bellek CPU ile paylaşımlı (ayrı VRAM yok).
- Eğitimde örnekleme her 10 batch'te bir, `optimizer.step()` sonrasında yapılıyor. Bu anda aktivasyonlar serbest bırakılmış oluyor, bu yüzden ölçülen peak değer fiilen **ağırlık + gradyan + Adam durumunu** yakalıyor (ölçülen 1,20 / 2,82 / 10,08 MB; teorik 4P = 0,82 / 2,44 / 7,95 MB).
- Teorik aktivasyon belleği (batch 32 için 14–17 MB) bu ölçümde görünmüyor. Gerçek tepe değer daha yüksek olabilir.
- MPS belleği veri oranından bağımsız (beklenen bir durum: veri GPU'ya batch batch taşınıyor).

## 3. Peak RAM (process RSS) model maliyetini yansıtmıyor
- Eğitim peak RAM değeri, beklenenin tersine Small > Deep (100% veride 1058 vs 804 MB). Standart sapmalar da büyük (±100–170 MB).
- Kodda her tekrar için veri `veri_yukle()` ile yükleniyor (tüm görüntüler liste → `torch.stack` ile tensöre çevriliyor). Ardından modeller **Small → Medium → Deep** sırasıyla aynı süreçte çalışıyor. Small, veri yüklemenin geçici tepesinden hemen sonra ölçülüyor.
- RSS, tüm süreci (veri seti tensörleri, Python, kütüphaneler) içeriyor. Model ağırlıkları ise yalnızca 0,2–2 MB.
- RAM'in veri oranıyla artması (veri seti RAM'de tutuluyor) beklenen ve doğru bir eğilim.
- Raporda: RSS'in **veri seti boyutunu ve süreç durumunu** ölçtüğü, model karmaşıklığını ayırt edemediği belirtilmeli. Sıra etkisi hipotez olarak sunulmalı.

## 4. Tahmin süresi şüpheli derecede uzun
- 10.000 test görüntüsü için 42–61 s (≈4–6 ms/görüntü). Oysa eğitimde, backward dahil, örnek başına ≈0,27–0,45 ms/epoch. Tahmin, eğitimdeki ileri geçişten ~10–15 kat yavaş görünüyor.
- Tahmin ölçülürken aynı anda çalışanlar: CodeCarbon tracker (1 s aralık) ve `BellekOlcer` thread'i (hedeflenen 0,1 s aralık; ancak set durumundaki Event için wait(0.1) hemen döndüğünden aralık uygulanmaz ve sık `psutil` / `torch.mps.*` çağrıları ile GIL rekabeti oluşabilir). Ayrıca her batch'te `.cpu().numpy()` senkronizasyonu yapılıyor. CodeCarbon'a göre tahmin sırasında CPU gücü eğitimdekinin ~3 katı (10,6 W'a karşı 3,8 W).
- Hipotez: Mutlak tahmin süreleri ölçüm yükünü (overhead) içeriyor. **Model sıralaması (Small < Medium < Deep) ölçümlerde teoriyle uyumlu** olsa da izleme yükü göreli karşılaştırmayı da etkileyebilir; mutlak ms değerleri "ölçüm araçları açıkken" diye nitelenmeli.
- %60 verideki tahmin süreleri, %20 ve %100'e göre biraz daha yüksek ve daha değişken. Test seti her durumda aynı olduğu için bu farkın sistem gürültüsü olduğu düşünülüyor.

## 5. Eğitim süresi: Medium > Deep (teoriyle çelişki)
- Teorik MAC: Small 5,6 M < Medium 10,4 M < Deep 15,2 M. Ölçülen eğitim süresi (100%): 268 s, 340 s, 285 s.
- Olası açıklamalar (hipotez, ölçülmedi):
  1. Küçük batch (32) ve küçük modellerde süreyi hesap değil, adım başına sabit maliyetler (kernel başlatma, `loss.item()` / `.sum().item()` senkronizasyonları) belirliyor.
  2. MPS'in farklı tensör şekilleri için seçtiği kernel'lerin verimliliği farklı olabilir (ör. Deep'in son katmanları 2×2'lik çok küçük haritalarda çalışıyor).
  3. Fansız MacBook Air'de termal kısma ve arka plan yükü (5 tekrarın std'si düşük olduğu için olasılık daha zayıf).
- Örnek başına epoch süresi veri oranıyla artıyor (Small: 270 → 357 µs). Uzun koşularda termal kısma olasılığını destekleyen bir işaret, ama kesin değil.
- Buna rağmen veriye göre ölçeklenme **doğrusal**: veri 5× → süre 4,5–4,9×, yani teorideki O(N) ile uyumlu.

## 6. Diğer yöntemsel notlar
- Eğitim süresi, her epoch'taki 5.000 görüntülük doğrulama geçişini de içeriyor (`train.py`).
- Precision/Recall/F1 **macro** ortalama.
- Tahmin ölçümünde ilk 3 batch ısınma olarak dışarıda bırakılıyor.
- Medium CNN her veri oranında en yüksek doğruluğu verdi. Deep CNN'in %100'de Medium'a yaklaşması (75,00 ± 0,47'ye karşı 75,49 ± 0,36), daha büyük modelin daha çok veriden yararlandığını gösteriyor. `final_sonuclari.csv` bunu destekliyor:
  - Deep CNN aşırı öğreniyor: %20 veride en iyi epoch'taki eğitim doğruluğu %89,6, test doğruluğu %62,2. En iyi epoch ortalaması erken (%20: 9,6; %100: 6,8). Augmentation/dropout yok.
  - Small CNN yetersiz öğreniyor (underfitting): eğitim doğruluğu %65–77, en iyi epoch ≈14/15. 15 epoch bu model için yetersiz olabilir.
  - Medium, bu iki uç arasında en iyi dengeyi kuruyor (en iyi epoch 10,6–13,2).
  - Bu durum, "en büyük model = en iyi doğruluk" olmadığını ve kapasite–veri dengesinin önemini gösteriyor.

## Ek metodoloji notları
- Aynı tekrar içinde modeller veri bölmelerini paylaşır; DataLoader generator ataması sampler generator'ını sıfırlamadığından batch sıraları aynı değildir. %100'de veri alt kümesi sabit, küçük oranlarda tekrar seed'i alt kümeyi de değiştirir.
- Toplam eğitim süresi doğrulama metriklerini ve iyileşen checkpoint ağırlıklarının CPU'ya kopyalanmasını içerir. Son ağırlık geri yükleme timer dışında kalır.
- Tahmin MPS zirvesi Small için 8,79 MiB, eğitimde 1,20 MiB; farklı örnekleme yöntemleri geçici aktivasyonları farklı yakalayabilir. Bu değerler gerçek tepe bellek karşılaştırması değildir.
