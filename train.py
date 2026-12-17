
import time
import os
import psutil
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import precision_score, recall_score, f1_score


def mps_senkronize():
    """MPS islemlerinin tamamlanmasini bekler."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def egitim_yap(
    model,
    egitim_yukleyici,
    dogrulama_yukleyici,
    cihaz,
    epoch_sayisi=15,
    ogrenme_orani=0.001
):

    model = model.to(cihaz)

    # Bellek olcumu icin baslangic degerleri
    surec = psutil.Process(os.getpid())

    mps_senkronize()

    baslangic_ram = (
        surec.memory_info().rss / (1024 ** 2)
    )

    en_yuksek_ram = baslangic_ram
    en_yuksek_mps = 0
    en_yuksek_surucu = 0

    if cihaz.type == "mps":
        en_yuksek_mps = (
            torch.mps.current_allocated_memory()
            / (1024 ** 2)
        )

        en_yuksek_surucu = (
            torch.mps.driver_allocated_memory()
            / (1024 ** 2)
        )

    def bellek_guncelle():
        """RAM ve MPS bellek degerlerini gunceller."""

        nonlocal en_yuksek_ram
        nonlocal en_yuksek_mps
        nonlocal en_yuksek_surucu

        ram = surec.memory_info().rss / (1024 ** 2)

        en_yuksek_ram = max(en_yuksek_ram, ram)

        if cihaz.type == "mps":
            mps = (
                torch.mps.current_allocated_memory()
                / (1024 ** 2)
            )

            surucu = (
                torch.mps.driver_allocated_memory()
                / (1024 ** 2)
            )

            en_yuksek_mps = max(en_yuksek_mps, mps)
            en_yuksek_surucu = max(en_yuksek_surucu, surucu)

    # Kayip fonksiyonu ve optimizasyon algoritmasi
    kayip_fonksiyonu = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=ogrenme_orani
    )

    sonuclar = []

    # En iyi model agirliklarini takip et
    en_iyi_dogrulama = -1.0
    en_iyi_epoch = 0
    en_iyi_agirliklar = None

    # Toplam egitim suresini olc
    mps_senkronize()
    toplam_baslangic = time.perf_counter()

    print("\nEgitim basliyor...", flush=True)

    for epoch in range(epoch_sayisi):

        mps_senkronize()
        epoch_baslangic = time.perf_counter()

        # -------------------------
        # EGITIM
        # -------------------------
        model.train()

        toplam_kayip = 0.0
        dogru_tahmin = 0
        toplam_goruntu = 0

        for i, (goruntuler, etiketler) in enumerate(egitim_yukleyici):

            goruntuler = goruntuler.to(cihaz)
            etiketler = etiketler.to(cihaz)

            optimizer.zero_grad()

            ciktilar = model(goruntuler)
            kayip = kayip_fonksiyonu(ciktilar, etiketler)

            kayip.backward()
            optimizer.step()

            toplam_kayip += (
                kayip.item() * goruntuler.size(0)
            )

            tahminler = torch.argmax(ciktilar, dim=1)

            dogru_tahmin += (
                (tahminler == etiketler).sum().item()
            )

            toplam_goruntu += etiketler.size(0)

            # Her 10 batch'te bir bellek olcumu
            if (i + 1) % 10 == 0:
                bellek_guncelle()

        egitim_kaybi = toplam_kayip / toplam_goruntu
        egitim_dogrulugu = dogru_tahmin / toplam_goruntu

        # -------------------------
        # DOGRULAMA
        # -------------------------
        model.eval()

        dogrulama_kaybi = 0.0
        dogru_tahmin = 0
        toplam_goruntu = 0

        gercek_etiketler = []
        tahmin_etiketleri = []

        with torch.no_grad():

            for i, (goruntuler, etiketler) in enumerate(dogrulama_yukleyici):

                goruntuler = goruntuler.to(cihaz)
                etiketler = etiketler.to(cihaz)

                ciktilar = model(goruntuler)
                kayip = kayip_fonksiyonu(ciktilar, etiketler)

                dogrulama_kaybi += (
                    kayip.item() * goruntuler.size(0)
                )

                tahminler = torch.argmax(ciktilar, dim=1)

                dogru_tahmin += (
                    (tahminler == etiketler).sum().item()
                )

                toplam_goruntu += etiketler.size(0)

                gercek_etiketler.extend(
                    etiketler.cpu().numpy()
                )

                tahmin_etiketleri.extend(
                    tahminler.cpu().numpy()
                )

                if (i + 1) % 10 == 0:
                    bellek_guncelle()

        dogrulama_kaybi /= toplam_goruntu
        dogrulama_dogrulugu = dogru_tahmin / toplam_goruntu

        # Siniflandirma metrikleri
        precision = precision_score(
            gercek_etiketler,
            tahmin_etiketleri,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            gercek_etiketler,
            tahmin_etiketleri,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            gercek_etiketler,
            tahmin_etiketleri,
            average="macro",
            zero_division=0
        )

        # Epoch suresini hesapla
        mps_senkronize()
        bellek_guncelle()

        epoch_bitis = time.perf_counter()
        epoch_suresi = epoch_bitis - epoch_baslangic

        # En iyi model agirliklarini sakla
        if dogrulama_dogrulugu > en_iyi_dogrulama:

            en_iyi_dogrulama = dogrulama_dogrulugu
            en_iyi_epoch = epoch + 1

            en_iyi_agirliklar = {
                anahtar: deger.detach().cpu().clone()
                for anahtar, deger in model.state_dict().items()
            }

        # Her epoch sonucunu kaydet
        sonuc = {
            "epoch": epoch + 1,
            "egitim_kaybi": egitim_kaybi,
            "egitim_dogrulugu": egitim_dogrulugu,
            "dogrulama_kaybi": dogrulama_kaybi,
            "dogrulama_dogrulugu": dogrulama_dogrulugu,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "sure": epoch_suresi
        }

        sonuclar.append(sonuc)

        # Epoch sonu bilgileri
        print(f"\nEpoch: {epoch + 1}/{epoch_sayisi}")
        print(f"Egitim kaybi: {egitim_kaybi:.4f}")
        print(f"Egitim dogrulugu: %{egitim_dogrulugu * 100:.2f}")
        print(f"Dogrulama kaybi: {dogrulama_kaybi:.4f}")
        print(f"Dogrulama dogrulugu: %{dogrulama_dogrulugu * 100:.2f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Epoch suresi: {epoch_suresi:.2f} saniye")

        if epoch + 1 == en_iyi_epoch:
            print("En iyi model guncellendi.")

    # Toplam egitim suresini hesapla
    mps_senkronize()
    toplam_bitis = time.perf_counter()
    toplam_egitim_suresi = toplam_bitis - toplam_baslangic

    # En iyi agirliklari modele geri yukle
    model.load_state_dict(en_iyi_agirliklar)

    print("\nEgitim tamamlandi.")
    print("En iyi epoch:", en_iyi_epoch)
    print(
        "En iyi dogrulama dogrulugu: "
        f"%{en_iyi_dogrulama * 100:.2f}"
    )
    print(
        "Toplam egitim ve dogrulama suresi: "
        f"{toplam_egitim_suresi:.2f} saniye"
    )

    # Son bellek olcumu
    mps_senkronize()
    bellek_guncelle()

    bellek_sonucu = {
        "baslangic_ram_mb": baslangic_ram,
        "en_yuksek_ram_mb": en_yuksek_ram,
        "ram_artisi_mb": max(
            0, en_yuksek_ram - baslangic_ram
        )
    }

    if cihaz.type == "mps":
        bellek_sonucu["en_yuksek_mps_mb"] = en_yuksek_mps
        bellek_sonucu["en_yuksek_mps_surucu_mb"] = en_yuksek_surucu

    # En iyi epoch ve toplam sure bilgilerini sonuca ekle
    sonuclar[-1]["en_iyi_epoch"] = en_iyi_epoch
    sonuclar[-1]["en_iyi_dogrulama_dogrulugu"] = en_iyi_dogrulama
    sonuclar[-1]["toplam_egitim_suresi"] = toplam_egitim_suresi

    return model, sonuclar, bellek_sonucu
