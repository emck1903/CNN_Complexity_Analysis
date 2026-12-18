# CNN Complexity Analysis — BYM303

Small, Medium ve Deep CNN mimarilerinin CIFAR-10 sınıflandırma görevi üzerindeki zaman, bellek, enerji ve performans analizidir. 3 model × 3 veri oranı × 5 tekrar = 45 deney. Eğitim ve inference için toplam 90 enerji kaydı vardır. CPU+RAM enerji tahminlerine Apple M2 GPU enerjisi dahil değildir.

## Sonuçları doğrulama ve grafikleri yeniden oluşturma
```bash
python verify_results.py
python -m pip install -r requirements-analysis.txt
python teorik_karmasiklik.py
python grafikler.py
```
Doğrulama betiği salt okunurdur. Teorik analiz ve grafik üretimi final deney CSV dosyalarını değiştirmez.

## Orijinal deney ortamı
Apple M2, 8 GB birleşik bellek, macOS 15.3.2 (arm64), Python 3.13.7; kullanılan paket sürümleri requirements.txt içinde kayıtlıdır. Orijinal kod MPS yoksa CPU kullanır. Başka donanımda aynı ölçümler beklenmez.

Yeni deney için ayrı bir proje kopyası açın; arşivlenmiş final sonuçları koruyun.
```bash
python -m venv .venv
# Ortamı işletim sisteminize uygun biçimde etkinleştirin.
python -m pip install -r requirements.txt
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', train=True, download=True); CIFAR10('./data', train=False, download=True)"
python main.py
```
main.py mevcut sonuçları kullanarak tamamlanmış deneyleri atlayabilir ve özet dosyasını yeniden yazabilir. Sürüm uyumluluğu platforma göre değişir.

## Teslim kapsamı
Orijinal model, eğitim, ölçüm ve deney kodları aynen korunmuştur. results/final_*.csv dosyaları değiştirilmemiştir. Boş ve kullanılmayan config.py, .git geçmişi, pilot deneyler ve iç devir notu teslimden çıkarılmıştır. Ölçüm sınırlılıkları analiz/olcum_sinirliliklari.md ve makalede açıklanmıştır. Orijinal Event.wait() davranışı ve ortak sampler kullanımı korunmuştur; düzeltilmiş ölçümler yapılmış gibi raporlanmamıştır.
