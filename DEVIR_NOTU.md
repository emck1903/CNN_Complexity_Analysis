# BYM303 CNN Complexity Analysis – Devir Notu (2. devir)

**Son teslim: 18 Aralık 2026 Cuma 23:59. Teslim e-postayla yapılacak.** Ekte rapor ve kod ZIP'i olacak; e-postada tüm üyeler "Öğrenci No – Ad Soyad" biçiminde yazılacak.

## Bu devirde yapılanlar
Mevcut hiçbir dosya değiştirilmedi. `results/*.csv` ve kodlar yalnızca okundu. Eklenen dosyalar:

| Dosya | Açıklama |
|---|---|
| `teorik_karmasiklik.py` | Mimariden katman katman parametre, MAC ve bellek hesabı yapar (torch gerekmez). Parametre sayılarını `final_ozet.csv` ile doğrular. |
| `analiz/teorik_karmasiklik.csv`, `analiz/teorik_katmanlar.csv` | Scriptin çıktıları |
| `analiz/teorik_karmasiklik.md` | **Theoretical Background and Complexity Analysis** bölümü için formüller, tablolar ve teori–deney karşılaştırması |
| `analiz/olcum_sinirliliklari.md` | **Methodology / Discussion** için donanım ve yazılım bilgisi, ölçüm sınırlılıkları ve açıklanması gereken bulgular |
| `grafikler.py` | `final_ozet.csv`'den figür üretir (PNG 300 dpi + PDF, İngilizce etiketli) |
| `figures/` | 6 figür (aşağıda) |

Yeniden üretmek için (sırayla çalıştırın; gereken paketler: matplotlib, numpy):

```
python teorik_karmasiklik.py
python grafikler.py
```

## Figürler (hata çubukları: 5 tekrarın ±1 standart sapması)
1. `fig1_performance_vs_data`: (a) test accuracy, (b) macro F1; veri oranına göre
2. `fig2_time_vs_data`: (a) eğitim süresi (15 epoch, doğrulama dahil), (b) görüntü başına tahmin süresi
3. `fig3_memory`: (a) eğitim peak RAM, (b) tahmin peak RAM, (c) eğitim peak MPS
4. `fig4_energy`: (a) eğitim enerjisi, (b) tahmin enerjisi (CodeCarbon, CPU+RAM)
5. `fig5_tradeoff`: doğruluk–enerji ve doğruluk–tahmin süresi trade-off'u
6. `fig6_theory_vs_measured`: Small CNN = 1 alınarak parametre ve MAC (teori) ile süre, enerji ve MPS (ölçüm) karşılaştırması

## Öne çıkan bulgular (rapora taşınacak)
- Parametre sayısı 1 : 3 : 9,7 oranında artarken forward MAC yalnızca 1 : 1,8 : 2,7 oranında artıyor. Her blokta kanal sayısı ikiye katlanıp uzamsal boyut dörde bölündüğü için 2., 3. ve 4. conv katmanlarının MAC'i eşit.
- Ölçülen süre oranları MAC oranlarından çok daha düz. Ayrıca eğitimde Medium, Deep'ten yavaş; sabit maliyetler baskın (hipotez).
- Peak MPS belleği parametre oranını izliyor (ağırlık + gradyan + Adam durumu).
- Veri 5 katına çıkınca eğitim süresi 4,5–4,9 kat artıyor; bu, teorideki O(N) ölçeklenmeyle uyumlu.
- Deep CNN aşırı öğreniyor, Small CNN yetersiz öğreniyor; Medium en iyi dengede ve her veri oranında en yüksek doğruluk onda.
- Enerjide GPU payı ölçülmedi (`gpu_count = 0`); peak RAM model sırasından etkileniyor; tahmin süreleri ölçüm yükünü içeriyor. Ayrıntılar `analiz/olcum_sinirliliklari.md` dosyasında.

## Kalan işler (sırasıyla)
1. **Şablon:** Önerilen AISCI 2027 (IEEE Conference, 2 sütun). Güncel kurallar ve sayfa sınırı konferans sitesinden kontrol edilmeli. Dil: İngilizce (BYM303 için Türkçe de serbest).
2. **Related Work:** `../Literature Review/` klasöründeki 7 PDF'ten kısa literatür özeti ve kaynakça. Ayrıca CIFAR-10 (Krizhevsky 2009), PyTorch, CodeCarbon ve CNN temel kaynakları eklenmeli.
3. **Rapor bölümleri:** Title/Authors/Abstract/Keywords → Introduction → Related Work → Theoretical Background (`analiz/teorik_karmasiklik.md`) → Methodology & Setup (donanım ve ayarlar `olcum_sinirliliklari.md` başında) → Results & Discussion (figürler, `final_ozet.csv`'den mean ± std tablosu, sınırlılıklar) → Conclusion & Future Work → References.
   - Teori ile deney ayrı bölümlerde tutulmalı; Discussion'da ilişkilendirilmeli.
   - Hipotez olarak işaretli açıklamalar ölçülmüş gibi yazılmamalı.
4. **Paketleme:** Kod ZIP'i (`data/`, `.venv/`, `__pycache__` hariç; `results/`, `figures/`, `analiz/` dahil) ya da erişilebilir repo linki, rapor PDF'i ve e-posta metni (grup üyeleri).
   - `results/pilot_*.csv` dosyaları ön deneme kayıtları; raporda kullanılmamalı. ZIP'e konulup konulmayacağına grup karar vermeli.

## Kurallar (devam ediyor)
- 45 deney yeniden çalıştırılmayacak; `final_sonuclari.csv`, `final_ozet.csv` ve `final_enerji.csv` değiştirilmeyecek.
- Sonuç uydurulmayacak; yalnızca 5 tekrarın ortalaması ve standart sapması kullanılacak.
