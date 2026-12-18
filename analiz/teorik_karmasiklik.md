# Teorik Karmaşıklık Analizi (rapor bölümü için taslak notlar)

Kaynak: `teorik_karmasiklik.py` → `analiz/teorik_karmasiklik.csv`, `analiz/teorik_katmanlar.csv`.
Değerler `models/cnn_models.py` mimarisinden hesaplanmıştır; parametre sayıları
`results/final_ozet.csv` ile birebir doğrulanmıştır. **Bu bölüm teoriktir; deneysel
değerler ayrı tutulmuştur (bkz. en alttaki karşılaştırma).**

## 1. Mimari

Her blok: `Conv2d(3×3, padding=1) → ReLU → MaxPool2d(2)`; ardından
`AdaptiveAvgPool2d(2×2) → Flatten → Linear(4·C_L, 128) → ReLU → Linear(128, 10)`.

| Model | Kanal listesi | Conv blok | Son feature map | FC giriş |
|---|---|---|---|---|
| Small CNN | 32, 64 | 2 | 64×8×8 → 64×2×2 | 256 |
| Medium CNN | 32, 64, 128 | 3 | 128×4×4 → 128×2×2 | 512 |
| Deep CNN | 32, 64, 128, 256 | 4 | 256×2×2 → 256×2×2 | 1024 |

## 2. Formüller

Bir konvolüsyon katmanı (girdi `C_in×H×W`, `C_out` filtre, `K×K` çekirdek, padding ile çıktı `H×W`):

- Parametre: `P = K²·C_in·C_out + C_out`
- Forward maliyet (çarp-topla, MAC): `M = H·W·K²·C_in·C_out`  → zaman karmaşıklığı `O(H·W·K²·C_in·C_out)`
- Çıktı aktivasyonu: `H·W·C_out` eleman

Tam bağlı katman: `P = d_in·d_out + d_out`, `M = d_in·d_out`.

Model geneli (görüntü başına forward maliyet `F = Σ M_l`):

- Eğitim zamanı: `T_train = O(E · N · 3F)` (forward + yaklaşık 2× backward; E = epoch, N = eğitim örneği). **N'ye göre doğrusal.**
- Tahmin zamanı: `T_inf = O(N_test · F)`.
- Bellek: `S = O(P)` (ağırlıklar) + `O(4P)` (Adam ile: ağırlık + gradyan + m + v) + `O(B · Σ aktivasyon)` (geri yayılım için saklanan feature map'ler, B = batch).

**Önemli gözlem:** Bu mimaride her blokta kanal sayısı 2 katına çıkarken uzamsal boyut
4'e bölünüyor. Bu yüzden 2., 3. ve 4. conv katmanlarının her biri **aynı MAC'e** sahip
(16·16·9·32·64 = 8·8·9·64·128 = 4·4·9·128·256 = 4.718.592). Parametre sayısı ise
`C_in·C_out` ile 4 kat artıyor. Sonuç: **parametre ~10× artarken hesap yükü yalnızca ~2,7× artıyor.**
Yani karmaşıklık yalnızca parametre sayısıyla değerlendirilemez; feature map boyutu belirleyicidir.

## 3. Katman tablosu (MAC = görüntü başına forward çarp-topla)

| Katman | Giriş → Çıkış | Parametre | MAC |
|---|---|---:|---:|
| Conv1 3→32 | 3×32×32 → 32×16×16 | 896 | 884.736 |
| Conv2 32→64 | 32×16×16 → 64×8×8 | 18.496 | 4.718.592 |
| Conv3 64→128 | 64×8×8 → 128×4×4 | 73.856 | 4.718.592 |
| Conv4 128→256 | 128×4×4 → 256×2×2 | 295.168 | 4.718.592 |
| FC1 (Small / Medium / Deep) | 256 / 512 / 1024 → 128 | 32.896 / 65.664 / 131.200 | 32.768 / 65.536 / 131.072 |
| FC2 | 128 → 10 | 1.290 | 1.280 |

## 4. Model özeti

| Model | Parametre | Forward MAC / görüntü | Eğitim FLOP / görüntü (≈6·MAC) | Conv MAC payı | Parametre belleği | Adam durumu (4P) | Aktivasyon (batch 32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small CNN | 53.578 (1,00×) | 5,64 M (1,00×) | 33,8 M | %99,3 | 0,20 MB | 0,82 MB | 13,9 MB |
| Medium CNN | 160.202 (2,99×) | 10,39 M (1,84×) | 62,3 M | %99,3 | 0,61 MB | 2,44 MB | 16,2 MB |
| Deep CNN | 520.906 (9,72×) | 15,17 M (2,69×) | 91,0 M | %99,1 | 1,99 MB | 7,95 MB | 17,4 MB |

- Hesap yükünün %99'u konvolüsyon katmanlarında; parametrelerin ise büyük kısmı son conv ve FC1'de (Deep'te Conv4 + FC1 = %82).
- Aktivasyon belleğine en büyük katkı ilk katman (32×32×32). Bu yüzden model derinleştikçe aktivasyon belleği sadece %25 artıyor.

## 5. Teori ↔ deney karşılaştırması (deneysel değerler `final_ozet.csv`, %100 veri, Small = 1)

| Ölçüt | Medium | Deep | Yorum |
|---|---:|---:|---|
| Parametre (teori) | 2,99× | 9,72× | |
| Forward MAC (teori) | 1,84× | 2,69× | Beklenen süre sırası: Small < Medium < Deep |
| Eğitim süresi (ölçüm) | 1,27× | 1,06× | Teoriden çok daha düz; Medium > Deep → **teoriyle uyuşmuyor** |
| Tahmin süresi (ölçüm) | 1,12× | 1,28× | Sıra teoriyle uyumlu, oranlar çok daha küçük |
| Eğitim enerjisi (ölçüm) | 1,24× | 1,03× | Eğitim süresini takip ediyor (E = P_ort · T) |
| Peak MPS bellek (ölçüm) | 2,36× | 8,42× | **Parametre oranını takip ediyor** (bkz. 4P: 0,82 / 2,44 / 7,95 MB vs ölçülen 1,20 / 2,82 / 10,08 MB) |
| Eğitim süresi %20 → %100 | ~4,9× | ~4,5× | Veri 5× → süre ~4,5–4,9×: **O(N) doğrusal ölçeklenme doğrulanıyor** |

Yorum önerisi: Bu küçük modellerde (≤15 M MAC/görüntü) ve batch 32'de, Apple M2 GPU'su
hesap sınırına ulaşmıyor; adım başına sabit maliyetler (kernel başlatma, CPU↔MPS
senkronizasyonu, `loss.item()`, Python döngüsü, veri kopyalama) toplam süreye baskın.
Bu nedenle ölçülen süre oranları MAC oranlarından çok daha düz. Medium'un Deep'ten
yavaş çıkması teorik maliyetle açıklanamaz; olası nedenler `olcum_sinirliliklari.md`
içinde listelenmiştir (hipotez olarak sunulmalı).
