"""
Teorik karmasiklik analizi (torch gerektirmez).

models/cnn_models.py icindeki mimari birebir takip edilerek
her model icin katman katman su degerler hesaplanir:
  - parametre sayisi
  - ileri yayilim (forward) MAC sayisi (goruntu basina)
  - aktivasyon (feature map) boyutlari ve bellek ihtiyaci

Mimari (her blok): Conv2d(3x3, padding=1) -> ReLU -> MaxPool2d(2)
Ardindan: AdaptiveAvgPool2d(2x2) -> Flatten -> Linear(C*4, 128) -> ReLU -> Linear(128, 10)

Ciktilar:
  analiz/teorik_karmasiklik.csv   (model ozet tablosu)
  analiz/teorik_katmanlar.csv     (katman katman tablo)

Not: Deneysel CSV dosyalarina dokunulmaz. Hesaplanan parametre
sayilari results/final_ozet.csv icindeki degerlerle karsilastirilir.
"""

import csv
from pathlib import Path

MODELLER = {
    "Kucuk CNN": [32, 64],
    "Orta CNN": [32, 64, 128],
    "Derin CNN": [32, 64, 128, 256],
}

GIRIS = (3, 32, 32)      # C, H, W
K = 3                    # cekirdek boyutu
GIZLI = 128              # tam bagli gizli katman
SINIF = 10
BATCH = 32
BAYT = 4                 # float32

KLASOR = Path(__file__).resolve().parent
CIKTI = KLASOR / "analiz"


def model_analizi(kanal_listesi):
    c, h, w = GIRIS
    katmanlar = []

    for i, c_out in enumerate(kanal_listesi, start=1):
        param = K * K * c * c_out + c_out
        mac = h * w * K * K * c * c_out          # padding=1 -> cikti H x W
        conv_akt = h * w * c_out                 # conv ciktisi (ReLU ayni boyut)
        h2, w2 = h // 2, w // 2
        pool_akt = h2 * w2 * c_out
        katmanlar.append({
            "katman": f"Conv{i} ({c}->{c_out})",
            "giris": f"{c}x{h}x{w}",
            "cikti": f"{c_out}x{h2}x{w2}",
            "parametre": param,
            "mac": mac,
            # conv + relu + pool ciktilari geri yayilim icin saklanir
            "aktivasyon": 2 * conv_akt + pool_akt,
        })
        c, h, w = c_out, h2, w2

    # AdaptiveAvgPool2d((2,2))
    katmanlar.append({
        "katman": "AdaptiveAvgPool(2x2)",
        "giris": f"{c}x{h}x{w}",
        "cikti": f"{c}x2x2",
        "parametre": 0,
        "mac": c * h * w,                         # ortalama icin toplama
        "aktivasyon": c * 4,
    })
    duz = c * 4
    katmanlar.append({
        "katman": f"FC1 ({duz}->{GIZLI})",
        "giris": str(duz),
        "cikti": str(GIZLI),
        "parametre": duz * GIZLI + GIZLI,
        "mac": duz * GIZLI,
        "aktivasyon": 2 * GIZLI,
    })
    katmanlar.append({
        "katman": f"FC2 ({GIZLI}->{SINIF})",
        "giris": str(GIZLI),
        "cikti": str(SINIF),
        "parametre": GIZLI * SINIF + SINIF,
        "mac": GIZLI * SINIF,
        "aktivasyon": SINIF,
    })
    return katmanlar


def olculen_parametreler():
    yol = KLASOR / "results" / "final_ozet.csv"
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8") as f:
        return {
            s["model"]: int(float(s["parametre_sayisi_ortalama"]))
            for s in csv.DictReader(f)
        }


def main():
    CIKTI.mkdir(exist_ok=True)
    olculen = olculen_parametreler()

    ozet, tum_katmanlar = [], []
    for isim, kanallar in MODELLER.items():
        katmanlar = model_analizi(kanallar)
        for k in katmanlar:
            tum_katmanlar.append({"model": isim, **k})

        param = sum(k["parametre"] for k in katmanlar)
        mac = sum(k["mac"] for k in katmanlar)
        conv_mac = sum(k["mac"] for k in katmanlar if k["katman"].startswith("Conv"))
        akt = sum(k["aktivasyon"] for k in katmanlar) + 3 * 32 * 32

        if isim in olculen and olculen[isim] != param:
            raise SystemExit(
                f"{isim}: hesaplanan {param} != CSV {olculen[isim]}"
            )

        ozet.append({
            "model": isim,
            "conv_blok": len(kanallar),
            "parametre": param,
            "conv_parametre_orani": round(
                sum(k["parametre"] for k in katmanlar if k["katman"].startswith("Conv")) / param, 4),
            "forward_mac_goruntu": mac,
            "conv_mac_orani": round(conv_mac / mac, 4),
            "forward_flop_goruntu": 2 * mac,
            # egitim adimi ~ 3x forward (forward + 2x backward) yaklasimi
            "egitim_flop_goruntu": 6 * mac,
            "parametre_bellek_mb": param * BAYT / 1024**2,
            # Adam: agirlik + gradyan + m + v = 4 kopya
            "adam_egitim_durum_bellek_mb": 4 * param * BAYT / 1024**2,
            "aktivasyon_eleman_goruntu": akt,
            "aktivasyon_bellek_batch32_mb": akt * BATCH * BAYT / 1024**2,
        })

    with open(CIKTI / "teorik_karmasiklik.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=ozet[0].keys())
        y.writeheader()
        y.writerows(ozet)

    with open(CIKTI / "teorik_katmanlar.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=tum_katmanlar[0].keys())
        y.writeheader()
        y.writerows(tum_katmanlar)

    taban = ozet[0]
    print(f"{'Model':10} {'Param':>9} {'MAC/goruntu':>12} {'xParam':>7} {'xMAC':>6} {'Akt.MB(b32)':>11}")
    for s in ozet:
        print(f"{s['model']:10} {s['parametre']:>9,} {s['forward_mac_goruntu']:>12,} "
              f"{s['parametre'] / taban['parametre']:>7.2f} "
              f"{s['forward_mac_goruntu'] / taban['forward_mac_goruntu']:>6.2f} "
              f"{s['aktivasyon_bellek_batch32_mb']:>11.2f}")
    print("Parametre sayilari final_ozet.csv ile dogrulandi." if olculen else
          "Uyari: final_ozet.csv bulunamadi, dogrulama yapilmadi.")


if __name__ == "__main__":
    main()
