"""
Rapor grafikleri.

results/final_ozet.csv (5 tekrarin ortalama ve standart sapmasi) ve
analiz/teorik_karmasiklik.csv dosyalarini SADECE OKUR; figures/ klasorune
PNG (300 dpi) ve PDF ciktilar uretir. Deney CSV'lerine yazmaz.

Hata cubuklari: 5 tekrarin +-1 standart sapmasi.
Etiketler, raporun Ingilizce yazilacagi dusunulerek Ingilizcedir.

Calistirma:  python teorik_karmasiklik.py && python grafikler.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KLASOR = Path(__file__).resolve().parent
OZET = KLASOR / "results" / "final_ozet.csv"
TEORIK = KLASOR / "analiz" / "teorik_karmasiklik.csv"
CIKTI = KLASOR / "figures"

MODELLER = ["Kucuk CNN", "Orta CNN", "Derin CNN"]
ETIKET = {"Kucuk CNN": "Small CNN", "Orta CNN": "Medium CNN", "Derin CNN": "Deep CNN"}
# Sabit sira: model kimligi her grafikte ayni renk ve isaretle gosterilir
RENK = {"Kucuk CNN": "#257de0", "Orta CNN": "#f47230", "Derin CNN": "#00b894"}
ISARET = {"Kucuk CNN": "o", "Orta CNN": "s", "Derin CNN": "^"}
ORANLAR = [0.2, 0.6, 1.0]
ORAN_ETIKET = ["20%", "60%", "100%"]

METIN = "#191919"
IKINCIL = "#666666"
IZGARA = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": IKINCIL,
    "axes.labelcolor": METIN,
    "xtick.color": IKINCIL,
    "ytick.color": IKINCIL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": IZGARA,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def ozet_oku():
    with open(OZET, encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    veri = {}
    for s in satirlar:
        veri[(s["model"], float(s["veri_orani"]))] = {
            k: float(v) for k, v in s.items() if k not in ("model",)
        }
    return veri


def seri(veri, model, alan, carpan=1.0):
    ort = np.array([veri[(model, o)][alan + "_ortalama"] for o in ORANLAR]) * carpan
    std = np.array([veri[(model, o)][alan + "_standart_sapma"] for o in ORANLAR]) * carpan
    return ort, std


def cizgi_paneli(ax, veri, alan, carpan, baslik, y_etiket):
    x = np.arange(len(ORANLAR))
    for m in MODELLER:
        ort, std = seri(veri, m, alan, carpan)
        ax.errorbar(
            x, ort, yerr=std, color=RENK[m], marker=ISARET[m], markersize=6,
            markeredgecolor="white", markeredgewidth=1, linewidth=2,
            capsize=3, elinewidth=1.2, label=ETIKET[m],
        )
    ax.set_xticks(x, ORAN_ETIKET)
    ax.set_xlabel("Training data fraction (of 45,000 images)")
    ax.set_ylabel(y_etiket)
    ax.set_title(baslik, color=METIN, loc="left")


def cubuk_paneli(ax, veri, alan, carpan, baslik, y_etiket):
    x = np.arange(len(ORANLAR))
    genislik = 0.26
    for i, m in enumerate(MODELLER):
        ort, std = seri(veri, m, alan, carpan)
        ax.bar(
            x + (i - 1) * genislik, ort, genislik * 0.92, yerr=std,
            color=RENK[m], edgecolor="white", linewidth=1,
            error_kw={"elinewidth": 1, "capsize": 2.5, "ecolor": METIN},
            label=ETIKET[m],
        )
    ax.set_xticks(x, ORAN_ETIKET)
    ax.set_xlabel("Training data fraction (of 45,000 images)")
    ax.set_ylabel(y_etiket)
    ax.set_title(baslik, color=METIN, loc="left")


def ortak_lejant(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.06))


def kaydet(fig, ad):
    for uzanti in ("png", "pdf"):
        fig.savefig(CIKTI / f"{ad}.{uzanti}")
    plt.close(fig)
    print("Kaydedildi:", CIKTI / f"{ad}.png")


# ---------------------------------------------------------------
# Fig. 1 - Test accuracy ve macro F1 (veri oranina gore)
# ---------------------------------------------------------------
def fig_performans(veri):
    fig, eksen = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cizgi_paneli(eksen[0], veri, "test_accuracy", 100,
                 "(a) Test accuracy", "Accuracy (%)")
    cizgi_paneli(eksen[1], veri, "test_f1_score", 1,
                 "(b) Test macro F1-score", "Macro F1-score")
    ortak_lejant(fig, eksen[0])
    fig.tight_layout()
    kaydet(fig, "fig1_performance_vs_data")


# ---------------------------------------------------------------
# Fig. 2 - Egitim suresi ve goruntu basina tahmin suresi
# ---------------------------------------------------------------
def fig_zaman(veri):
    fig, eksen = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cizgi_paneli(eksen[0], veri, "egitim_suresi", 1,
                 "(a) Training time (15 epochs, incl. validation)", "Time (s)")
    eksen[0].set_ylim(bottom=0)
    cubuk_paneli(eksen[1], veri, "goruntu_basina_sure", 1000,
                 "(b) Inference time per test image", "Time (ms / image)")
    ortak_lejant(fig, eksen[0])
    fig.tight_layout()
    kaydet(fig, "fig2_time_vs_data")


# ---------------------------------------------------------------
# Fig. 3 - Bellek: peak RAM (process RSS) ve peak MPS (PyTorch ayrilan)
# ---------------------------------------------------------------
def fig_bellek(veri):
    fig, eksen = plt.subplots(1, 3, figsize=(7.0, 2.6))
    cubuk_paneli(eksen[0], veri, "egitim_en_yuksek_ram_mb", 1,
                 "(a) Peak RAM, training", "Process RSS (MB)")
    cubuk_paneli(eksen[1], veri, "tahmin_en_yuksek_ram_mb", 1,
                 "(b) Peak RAM, inference", "Process RSS (MB)")
    cubuk_paneli(eksen[2], veri, "egitim_en_yuksek_mps_mb", 1,
                 "(c) Peak MPS memory, training", "PyTorch-allocated (MB)")
    for ax in eksen:
        ax.set_xlabel("Training data fraction")
    ortak_lejant(fig, eksen[0])
    fig.tight_layout()
    kaydet(fig, "fig3_memory")


# ---------------------------------------------------------------
# Fig. 4 - Enerji (CodeCarbon tahmini, CPU+RAM; GPU dahil degil)
# ---------------------------------------------------------------
def fig_enerji(veri):
    fig, eksen = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cizgi_paneli(eksen[0], veri, "egitim_enerji_kwh", 1000,
                 "(a) Training energy (CodeCarbon estimate)", "Energy (Wh)")
    eksen[0].set_ylim(bottom=0)
    cubuk_paneli(eksen[1], veri, "tahmin_enerji_kwh", 1000,
                 "(b) Inference energy, 10,000 test images", "Energy (Wh)")
    ortak_lejant(fig, eksen[0])
    fig.tight_layout()
    kaydet(fig, "fig4_energy")


# ---------------------------------------------------------------
# Fig. 5 - Performans / maliyet trade-off
# ---------------------------------------------------------------
def fig_tradeoff(veri):
    fig, eksen = plt.subplots(1, 2, figsize=(7.0, 2.9))
    eksenler = [
        ("egitim_enerji_kwh", 1000, "Training energy (Wh)", "(a) Accuracy vs. training energy"),
        ("goruntu_basina_sure", 1000, "Inference time (ms / image)", "(b) Accuracy vs. inference time"),
    ]
    for ax, (alan, carpan, x_etiket, baslik) in zip(eksen, eksenler):
        for m in MODELLER:
            x, xs = seri(veri, m, alan, carpan)
            y, ys = seri(veri, m, "test_accuracy", 100)
            # Baglanti cizgisi yalnizca x'in veri oraniyla monoton arttigi (a) panelinde
            if alan == "egitim_enerji_kwh":
                ax.plot(x, y, color=RENK[m], linewidth=1.2, alpha=0.6, zorder=1)
            ax.errorbar(x, y, xerr=xs, yerr=ys, fmt=ISARET[m], color=RENK[m],
                        markersize=7, markeredgecolor="white", markeredgewidth=1,
                        elinewidth=1, capsize=2, label=ETIKET[m], zorder=2)
            # Sadece Medium CNN noktalari veri oranini etiketler (secici etiket)
            if m == "Orta CNN":
                for xi, yi, e in zip(x, y, ORAN_ETIKET):
                    ax.annotate(e, (xi, yi), textcoords="offset points",
                                xytext=(6, -10), fontsize=7.5, color=IKINCIL)
        ax.set_xlabel(x_etiket)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(baslik, color=METIN, loc="left")
        ax.grid(True, axis="both")
    ortak_lejant(fig, eksen[0])
    fig.text(0.5, -0.03, "Points per model: 20%, 60%, 100% training data "
             "(left to right in (a); labelled for Medium CNN). Error bars: ±1 SD over 5 runs.",
             ha="center", fontsize=7.5, color=IKINCIL)
    fig.tight_layout()
    kaydet(fig, "fig5_tradeoff")


# ---------------------------------------------------------------
# Fig. 6 - Teori ile deney: Small CNN = 1'e gore normalize (100% veri)
# ---------------------------------------------------------------
def fig_teori_deney(veri):
    with open(TEORIK, encoding="utf-8") as f:
        teorik = {s["model"]: s for s in csv.DictReader(f)}

    olcutler = [
        ("Parameters\n(theory)", lambda m: float(teorik[m]["parametre"])),
        ("Forward MACs\n(theory)", lambda m: float(teorik[m]["forward_mac_goruntu"])),
        ("Training time\n(measured)", lambda m: veri[(m, 1.0)]["egitim_suresi_ortalama"]),
        ("Inference time\n(measured)", lambda m: veri[(m, 1.0)]["goruntu_basina_sure_ortalama"]),
        ("Training energy\n(measured)", lambda m: veri[(m, 1.0)]["egitim_enerji_kwh_ortalama"]),
        ("Peak MPS mem.\n(measured)", lambda m: veri[(m, 1.0)]["egitim_en_yuksek_mps_mb_ortalama"]),
    ]
    taban = "Kucuk CNN"
    x = np.arange(len(olcutler))
    genislik = 0.26

    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    for i, m in enumerate(MODELLER):
        oran = [f(m) / f(taban) for _, f in olcutler]
        cubuklar = ax.bar(x + (i - 1) * genislik, oran, genislik * 0.92,
                          color=RENK[m], edgecolor="white", linewidth=1,
                          label=ETIKET[m])
        if m != taban:
            for c, v in zip(cubuklar, oran):
                ax.annotate(f"{v:.2f}×", (c.get_x() + c.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 2),
                            ha="center", fontsize=6.8, color=METIN)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_ylim(0.6, 14)
    ax.axhline(1, color=IKINCIL, linewidth=0.8)
    ax.set_xticks(x, [o for o, _ in olcutler])
    ax.set_ylabel("Relative to Small CNN (log scale)")
    ax.set_title("Theoretical cost vs. measured cost (100% training data)",
                 color=METIN, loc="left")
    fig.tight_layout()
    ortak_lejant(fig, ax)
    kaydet(fig, "fig6_theory_vs_measured")


def main():
    if not TEORIK.exists():
        raise SystemExit("Once 'python teorik_karmasiklik.py' calistirin.")
    CIKTI.mkdir(exist_ok=True)
    veri = ozet_oku()
    fig_performans(veri)
    fig_zaman(veri)
    fig_bellek(veri)
    fig_enerji(veri)
    fig_tradeoff(veri)
    fig_teori_deney(veri)


if __name__ == "__main__":
    main()
