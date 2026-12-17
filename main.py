
import torch
import csv
import random
import numpy as np
import statistics

from pathlib import Path
from codecarbon import OfflineEmissionsTracker

from models.cnn_models import (
    kucuk_cnn,
    orta_cnn,
    derin_cnn,
    parametre_sayisi
)

from data_loader import veri_yukle
from train import egitim_yap
from measurements.olcum import (
    tahmin_ve_metrik_olc,
    bellek_bilgisi,
    BellekOlcer
)


# ----------------------------------
# 1. GENEL AYARLAR
# ----------------------------------

cihaz = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

VERI_ORANLARI = [0.2, 0.6, 1.0]
TEKRAR_SAYISI = 5
EPOCH_SAYISI = 15
TOHUMLAR = [42, 43, 44, 45, 46]

sonuc_klasoru = Path("results")
sonuc_klasoru.mkdir(exist_ok=True)

print("Kullanilan cihaz:", cihaz)
print("Veri oranlari:", VERI_ORANLARI)
print("Tekrar sayisi:", TEKRAR_SAYISI)
print("Epoch sayisi:", EPOCH_SAYISI)


# ----------------------------------
# 2. MODEL FONKSIYONLARI
# ----------------------------------

model_fonksiyonlari = {
    "Kucuk CNN": kucuk_cnn,
    "Orta CNN": orta_cnn,
    "Derin CNN": derin_cnn
}


# ----------------------------------
# 3. SONUC DOSYASINI KAYDETME
# ----------------------------------

ham_dosya_yolu = sonuc_klasoru / "final_sonuclari.csv"


def ham_sonuclari_kaydet(sonuclar):

    if not sonuclar:
        return

    with open(
        ham_dosya_yolu,
        "w",
        newline="",
        encoding="utf-8"
    ) as dosya:

        alanlar = sonuclar[0].keys()

        yazici = csv.DictWriter(
            dosya,
            fieldnames=alanlar
        )

        yazici.writeheader()
        yazici.writerows(sonuclar)


# ----------------------------------
# 4. DENEYLER
# ----------------------------------

sonuc_listesi = []

# Daha once kaydedilmis deneyleri dosyadan yukle
if ham_dosya_yolu.exists():

    with open(
        ham_dosya_yolu,
        "r",
        newline="",
        encoding="utf-8"
    ) as dosya:

        okuyucu = csv.DictReader(dosya)

        for satir in okuyucu:

            satir["veri_orani"] = float(satir["veri_orani"])
            satir["tekrar"] = int(satir["tekrar"])
            satir["seed"] = int(satir["seed"])

            sonuc_listesi.append(satir)


# Tamamlanmis deneyleri belirle
tamamlanan_deneyler = {
    (
        satir["veri_orani"],
        satir["tekrar"],
        satir["model"]
    )
    for satir in sonuc_listesi
}


deney_sayisi = (
    len(model_fonksiyonlari)
    * len(VERI_ORANLARI)
    * TEKRAR_SAYISI
)

deney_no = len(sonuc_listesi)

print("\nOnceki deneylerden yuklenen:", deney_no)
print("Kalan deney sayisi:", deney_sayisi - deney_no)


for veri_orani in VERI_ORANLARI:

    for tekrar in range(TEKRAR_SAYISI):

        seed = TOHUMLAR[tekrar]

        # Bu tekrar icindeki uc model de tamamlanmissa atla
        tekrar_anahtarlari = {
            (veri_orani, tekrar + 1, isim)
            for isim in model_fonksiyonlari
        }

        if tekrar_anahtarlari.issubset(tamamlanan_deneyler):

            print(
                "\nBu veri orani ve tekrar daha once tamamlanmis.",
                "Atlanıyor:",
                veri_orani,
                tekrar + 1
            )

            continue

        print("\n" + "#" * 55)
        print("VERI ORANI:", veri_orani)
        print("TEKRAR:", tekrar + 1)
        print("TOHUM:", seed)
        print("#" * 55)

        # Ayni veri orani ve tekrar icin ortak veri bolunmesi
        egitim_yukleyici, dogrulama_yukleyici, test_yukleyici = veri_yukle(
            veri_orani=veri_orani,
            seed=seed
        )

        print(
            "Egitim goruntu sayisi:",
            len(egitim_yukleyici.dataset)
        )

        print(
            "Dogrulama goruntu sayisi:",
            len(dogrulama_yukleyici.dataset)
        )

        print(
            "Test goruntu sayisi:",
            len(test_yukleyici.dataset)
        )

        for isim, model_fonksiyonu in model_fonksiyonlari.items():

            anahtar = (veri_orani, tekrar + 1, isim)

            # Tamamlanmis deneyleri tekrar calistirma
            if anahtar in tamamlanan_deneyler:

                print(
                    "\nBu deney daha once tamamlanmis, atlaniyor:",
                    isim,
                    "Veri orani:",
                    veri_orani,
                    "Tekrar:",
                    tekrar + 1
                )

                continue

            deney_no += 1

            print("\n" + "=" * 55)
            print("DENEY:", deney_no, "/", deney_sayisi)
            print("MODEL:", isim)
            print("VERI ORANI:", veri_orani)
            print("TEKRAR:", tekrar + 1)
            print("=" * 55)

            # Rastgelelik tohumlarini ayarla
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            if cihaz.type == "mps":
                torch.mps.manual_seed(seed)

            # Her deney icin sifirdan model olustur
            model = model_fonksiyonu()

            parametre = parametre_sayisi(model)

            # Egitim verilerinin karistirilmasini sabitle
            egitim_yukleyici.generator = (
                torch.Generator().manual_seed(seed)
            )

            proje_adi = (
                isim
                + "_veri_" + str(veri_orani)
                + "_tekrar_" + str(tekrar + 1)
            )

            # ----------------------------------
            # 4.1 EGITIM ENERJISI VE BELLEK
            # ----------------------------------

            egitim_takipci = OfflineEmissionsTracker(
                project_name=proje_adi + "_Egitim",
                country_iso_code="TUR",
                output_dir="results",
                output_file="final_enerji.csv",
                measure_power_secs=1,
                tracking_mode="process",
                log_level="error"
            )

            egitim_takipci.start()

            try:

                egitilmis_model, sonuclar, egitim_bellek = egitim_yap(
                    model=model,
                    egitim_yukleyici=egitim_yukleyici,
                    dogrulama_yukleyici=dogrulama_yukleyici,
                    cihaz=cihaz,
                    epoch_sayisi=EPOCH_SAYISI
                )

            finally:

                egitim_co2 = egitim_takipci.stop()

            egitim_enerji = (
                egitim_takipci.final_emissions_data.energy_consumed
            )

            # En iyi epoch bilgileri
            son_epoch = sonuclar[-1]

            en_iyi_epoch = son_epoch["en_iyi_epoch"]

            en_iyi_sonuc = sonuclar[en_iyi_epoch - 1]

            toplam_egitim_suresi = (
                son_epoch["toplam_egitim_suresi"]
            )

            print("\nEn iyi epoch:", en_iyi_epoch)

            print(
                "En iyi dogrulama dogrulugu:",
                son_epoch["en_iyi_dogrulama_dogrulugu"]
            )

            print(
                "Toplam egitim suresi:",
                toplam_egitim_suresi
            )

            print("Egitim enerjisi:", egitim_enerji, "kWh")
            print("Egitim karbon salimi:", egitim_co2, "kg CO2e")

            # ----------------------------------
            # 4.2 TAHMIN, TEST METRIKLERI VE BELLEK
            # ----------------------------------

            tahmin_takipci = OfflineEmissionsTracker(
                project_name=proje_adi + "_Tahmin",
                country_iso_code="TUR",
                output_dir="results",
                output_file="final_enerji.csv",
                measure_power_secs=1,
                tracking_mode="process",
                log_level="error"
            )

            tahmin_bellek_olcer = BellekOlcer(cihaz)

            tahmin_takipci.start()
            tahmin_bellek_olcer.baslat()

            try:

                # Test verisi tek geciste islenir
                tahmin_sonucu = tahmin_ve_metrik_olc(
                    egitilmis_model,
                    test_yukleyici,
                    cihaz
                )

            finally:

                tahmin_bellek = tahmin_bellek_olcer.durdur()
                tahmin_co2 = tahmin_takipci.stop()

            tahmin_enerji = (
                tahmin_takipci.final_emissions_data.energy_consumed
            )

            print("\nTahmin enerjisi:", tahmin_enerji, "kWh")
            print("Tahmin karbon salimi:", tahmin_co2, "kg CO2e")

            # ----------------------------------
            # 4.3 ANLIK BELLEK BILGISI
            # ----------------------------------

            bellek = bellek_bilgisi(cihaz)

            # ----------------------------------
            # 4.4 SONUCLARI TOPLAMA
            # ----------------------------------

            satir = {

                "model": isim,
                "veri_orani": veri_orani,
                "tekrar": tekrar + 1,
                "seed": seed,

                "parametre_sayisi": parametre,

                "en_iyi_epoch": en_iyi_epoch,

                "egitim_suresi": toplam_egitim_suresi,

                "egitim_dogrulugu": en_iyi_sonuc["egitim_dogrulugu"],
                "dogrulama_dogrulugu": en_iyi_sonuc["dogrulama_dogrulugu"],

                "precision": en_iyi_sonuc["precision"],
                "recall": en_iyi_sonuc["recall"],
                "f1_score": en_iyi_sonuc["f1_score"],

                "test_accuracy": tahmin_sonucu["test_accuracy"],
                "test_precision": tahmin_sonucu["test_precision"],
                "test_recall": tahmin_sonucu["test_recall"],
                "test_f1_score": tahmin_sonucu["test_f1_score"],

                "toplam_tahmin_suresi": tahmin_sonucu["toplam_tahmin_suresi"],
                "goruntu_basina_sure": tahmin_sonucu["goruntu_basina_sure"],

                "anlik_ram_mb": bellek["ram_mb"],
                "mps_ayrilan_mb": bellek.get("mps_ayrilan_mb", 0),
                "mps_surucu_mb": bellek.get("mps_surucu_mb", 0),

                "egitim_en_yuksek_ram_mb": egitim_bellek["en_yuksek_ram_mb"],
                "egitim_ram_artisi_mb": egitim_bellek["ram_artisi_mb"],

                "egitim_en_yuksek_mps_mb": egitim_bellek.get(
                    "en_yuksek_mps_mb", 0
                ),

                "egitim_en_yuksek_mps_surucu_mb": egitim_bellek.get(
                    "en_yuksek_mps_surucu_mb", 0
                ),

                "tahmin_en_yuksek_ram_mb": tahmin_bellek["en_yuksek_ram_mb"],
                "tahmin_ram_artisi_mb": tahmin_bellek["ram_artisi_mb"],

                "tahmin_en_yuksek_mps_mb": tahmin_bellek.get(
                    "en_yuksek_mps_mb", 0
                ),

                "tahmin_en_yuksek_mps_surucu_mb": tahmin_bellek.get(
                    "en_yuksek_mps_surucu_mb", 0
                ),

                "egitim_enerji_kwh": egitim_enerji,
                "egitim_co2_kg": egitim_co2,

                "tahmin_enerji_kwh": tahmin_enerji,
                "tahmin_co2_kg": tahmin_co2
            }

            sonuc_listesi.append(satir)

            # Tamamlanan deneyi listeye ekle
            tamamlanan_deneyler.add(anahtar)

            # Her deneyden sonra sonuclari kaydet
            ham_sonuclari_kaydet(sonuc_listesi)

            print("\n", isim, "olcumleri tamamlandi.")

            print(
                "Test dogrulugu:",
                tahmin_sonucu["test_accuracy"]
            )

            print(
                "Test F1:",
                tahmin_sonucu["test_f1_score"]
            )

            print(
                "Kaydedilen deney:",
                len(sonuc_listesi),
                "/", deney_sayisi
            )

            del egitilmis_model
            del model

            if cihaz.type == "mps":
                torch.mps.empty_cache()


# ----------------------------------
# 5. HAM DENEY SONUCLARINI KAYDET
# ----------------------------------

ham_sonuclari_kaydet(sonuc_listesi)


# ----------------------------------
# 6. ORTALAMA VE STANDART SAPMA
# ----------------------------------

sayisal_alanlar = [
    "parametre_sayisi",
    "egitim_suresi",
    "egitim_dogrulugu",
    "dogrulama_dogrulugu",
    "precision",
    "recall",
    "f1_score",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1_score",
    "toplam_tahmin_suresi",
    "goruntu_basina_sure",
    "egitim_en_yuksek_ram_mb",
    "egitim_ram_artisi_mb",
    "egitim_en_yuksek_mps_mb",
    "egitim_en_yuksek_mps_surucu_mb",
    "tahmin_en_yuksek_ram_mb",
    "tahmin_ram_artisi_mb",
    "tahmin_en_yuksek_mps_mb",
    "tahmin_en_yuksek_mps_surucu_mb",
    "egitim_enerji_kwh",
    "egitim_co2_kg",
    "tahmin_enerji_kwh",
    "tahmin_co2_kg"
]

ozet_listesi = []

for isim in model_fonksiyonlari:

    for veri_orani in VERI_ORANLARI:

        grup = [
            satir for satir in sonuc_listesi
            if satir["model"] == isim
            and satir["veri_orani"] == veri_orani
        ]

        ozet_satiri = {
            "model": isim,
            "veri_orani": veri_orani,
            "tekrar_sayisi": len(grup)
        }

        for alan in sayisal_alanlar:

            degerler = [
                float(satir[alan]) for satir in grup
            ]

            ozet_satiri[alan + "_ortalama"] = (
                statistics.mean(degerler)
            )

            ozet_satiri[alan + "_standart_sapma"] = (
                statistics.stdev(degerler)
                if len(degerler) > 1
                else 0
            )

        ozet_listesi.append(ozet_satiri)


# ----------------------------------
# 7. OZET SONUCLARI KAYDET
# ----------------------------------

ozet_dosya_yolu = sonuc_klasoru / "final_ozet.csv"

with open(
    ozet_dosya_yolu,
    "w",
    newline="",
    encoding="utf-8"
) as dosya:

    alanlar = ozet_listesi[0].keys()

    yazici = csv.DictWriter(
        dosya,
        fieldnames=alanlar
    )

    yazici.writeheader()
    yazici.writerows(ozet_listesi)


# ----------------------------------
# 8. TAMAMLANDI
# ----------------------------------

print("\n" + "=" * 55)
print("TUM DENEYLER TAMAMLANDI!")
print("=" * 55)

print("Toplam deney sayisi:", len(sonuc_listesi))
print("Ham sonuclar:", ham_dosya_yolu)
print("Ortalama ve standart sapma:", ozet_dosya_yolu)
print("Enerji sonuclari: results/final_enerji.csv")
