

import time
import os
import threading
import psutil
import torch


def mps_senkronize():
    """MPS islemlerinin tamamlanmasini bekler."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


class BellekOlcer:
    """Islem boyunca gozlemlenen en yuksek RAM ve MPS bellegini olcer."""

    def __init__(self, cihaz, aralik=0.1):
        self.cihaz = cihaz
        self.aralik = aralik
        self.surec = psutil.Process(os.getpid())

        self.baslangic_ram = 0
        self.en_yuksek_ram = 0
        self.en_yuksek_mps = 0
        self.en_yuksek_surucu = 0

        self.calisiyor = threading.Event()
        self.thread = None

    def _olcum_yap(self):
        """Arka planda belirlenen araliklarla bellek olcumu yapar."""

        while self.calisiyor.is_set():
            try:
                # RAM olcumu
                ram = self.surec.memory_info().rss / (1024 ** 2)

                self.en_yuksek_ram = max(
                    self.en_yuksek_ram, ram
                )

                # MPS bellek olcumu
                if self.cihaz.type == "mps":
                    mps = (
                        torch.mps.current_allocated_memory()
                        / (1024 ** 2)
                    )

                    surucu = (
                        torch.mps.driver_allocated_memory()
                        / (1024 ** 2)
                    )

                    self.en_yuksek_mps = max(
                        self.en_yuksek_mps, mps
                    )

                    self.en_yuksek_surucu = max(
                        self.en_yuksek_surucu, surucu
                    )

            except psutil.Error:
                break

            except RuntimeError:
                break

            self.calisiyor.wait(self.aralik)

    def baslat(self):
        """Bellek olcumunu baslatir."""

        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("Bellek olcumu zaten devam ediyor.")

        mps_senkronize()

        # Baslangic RAM degeri
        self.baslangic_ram = (
            self.surec.memory_info().rss / (1024 ** 2)
        )

        self.en_yuksek_ram = self.baslangic_ram

        # Baslangic MPS degerleri
        if self.cihaz.type == "mps":
            self.en_yuksek_mps = (
                torch.mps.current_allocated_memory()
                / (1024 ** 2)
            )

            self.en_yuksek_surucu = (
                torch.mps.driver_allocated_memory()
                / (1024 ** 2)
            )

        self.calisiyor.set()

        self.thread = threading.Thread(
            target=self._olcum_yap,
            daemon=True
        )

        self.thread.start()

    def durdur(self):
        """Olcumu durdurur ve sonuclari dondurur."""

        self.calisiyor.clear()

        if self.thread is not None:
            self.thread.join()

        mps_senkronize()

        # Son RAM olcumu
        ram_son = (
            self.surec.memory_info().rss / (1024 ** 2)
        )

        self.en_yuksek_ram = max(
            self.en_yuksek_ram, ram_son
        )

        sonuc = {
            "baslangic_ram_mb": self.baslangic_ram,
            "en_yuksek_ram_mb": self.en_yuksek_ram,
            "ram_artisi_mb": max(
                0,
                self.en_yuksek_ram - self.baslangic_ram
            )
        }

        # Son MPS olcumleri
        if self.cihaz.type == "mps":
            mps_son = (
                torch.mps.current_allocated_memory()
                / (1024 ** 2)
            )

            surucu_son = (
                torch.mps.driver_allocated_memory()
                / (1024 ** 2)
            )

            self.en_yuksek_mps = max(
                self.en_yuksek_mps, mps_son
            )

            self.en_yuksek_surucu = max(
                self.en_yuksek_surucu, surucu_son
            )

            sonuc["en_yuksek_mps_mb"] = self.en_yuksek_mps

            sonuc["en_yuksek_mps_surucu_mb"] = (
                self.en_yuksek_surucu
            )

        return sonuc


def bellek_bilgisi(cihaz):
    """Anlik RAM ve MPS bellek kullanimini olcer."""

    surec = psutil.Process(os.getpid())

    ram_mb = (
        surec.memory_info().rss / (1024 ** 2)
    )

    sonuc = {
        "ram_mb": ram_mb
    }

    if cihaz.type == "mps":
        mps_senkronize()

        sonuc["mps_ayrilan_mb"] = (
            torch.mps.current_allocated_memory()
            / (1024 ** 2)
        )

        sonuc["mps_surucu_mb"] = (
            torch.mps.driver_allocated_memory()
            / (1024 ** 2)
        )

    return sonuc


def tahmin_suresi_olc(model, test_yukleyici, cihaz):
    """Modelin test verisi uzerindeki tahmin suresini olcer."""

    model.eval()
    model = model.to(cihaz)

    toplam_goruntu = 0

    # Isinma asamasi: ilk uc batch olculmez.
    with torch.no_grad():
        for i, (goruntuler, _) in enumerate(test_yukleyici):
            if i >= 3:
                break

            goruntuler = goruntuler.to(cihaz)
            model(goruntuler)

    # Isinma islemlerinin tamamlanmasini bekle.
    mps_senkronize()

    # Gercek tahmin suresini olc.
    baslangic = time.perf_counter()

    with torch.no_grad():
        for goruntuler, _ in test_yukleyici:
            goruntuler = goruntuler.to(cihaz)
            model(goruntuler)

            toplam_goruntu += goruntuler.size(0)

    # Tum MPS islemlerinin bitmesini bekle.
    mps_senkronize()

    bitis = time.perf_counter()

    toplam_sure = bitis - baslangic

    if toplam_goruntu == 0:
        raise ValueError("Test veri yukleyicisi bos.")

    goruntu_basina_sure = (
        toplam_sure / toplam_goruntu
    )

    return {
        "toplam_tahmin_suresi": toplam_sure,
        "goruntu_basina_sure": goruntu_basina_sure,
        "toplam_goruntu": toplam_goruntu
    }

def tahmin_ve_metrik_olc(model, test_yukleyici, cihaz):
    """Tek test gecisinde tahmin suresi ve siniflandirma metriklerini olcer."""

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    model.eval()
    model = model.to(cihaz)

    gercek_etiketler = []
    tahmin_etiketler = []
    toplam_goruntu = 0

    # Isinma asamasi: ilk uc batch olculmez.
    with torch.no_grad():
        for i, (goruntuler, _) in enumerate(test_yukleyici):
            if i >= 3:
                break

            goruntuler = goruntuler.to(cihaz)
            model(goruntuler)

    mps_senkronize()

    # Test verisi uzerinde tek gecis
    baslangic = time.perf_counter()

    with torch.no_grad():
        for goruntuler, etiketler in test_yukleyici:

            goruntuler = goruntuler.to(cihaz)

            ciktilar = model(goruntuler)
            tahminler = torch.argmax(ciktilar, dim=1)

            gercek_etiketler.extend(etiketler.cpu().numpy())
            tahmin_etiketler.extend(tahminler.cpu().numpy())

            toplam_goruntu += goruntuler.size(0)

    mps_senkronize()

    bitis = time.perf_counter()

    if toplam_goruntu == 0:
        raise ValueError("Test veri yukleyicisi bos.")

    toplam_sure = bitis - baslangic

    return {
        "toplam_tahmin_suresi": toplam_sure,
        "goruntu_basina_sure": toplam_sure / toplam_goruntu,
        "toplam_goruntu": toplam_goruntu,

        "test_accuracy": accuracy_score(
            gercek_etiketler, tahmin_etiketler
        ),

        "test_precision": precision_score(
            gercek_etiketler,
            tahmin_etiketler,
            average="macro",
            zero_division=0
        ),

        "test_recall": recall_score(
            gercek_etiketler,
            tahmin_etiketler,
            average="macro",
            zero_division=0
        ),

        "test_f1_score": f1_score(
            gercek_etiketler,
            tahmin_etiketler,
            average="macro",
            zero_division=0
        )
    }
