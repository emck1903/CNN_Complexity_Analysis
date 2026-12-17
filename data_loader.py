
import torch
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import train_test_split


# Genel ayarlar
VERI_KLASORU = "./data"
BATCH_SIZE = 32
TOHUM = 42


# CIFAR-10 normalizasyon degerleri
DONUSUM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])


def veri_yukle(veri_orani=1.0, seed=42):

    if veri_orani not in [0.2, 0.6, 1.0]:
        raise ValueError(
            "Veri orani 0.2, 0.6 veya 1.0 olmali."
        )

    print("\nVeri setleri hazirlaniyor...", flush=True)

    # CIFAR-10 egitim veri seti
    egitim_verisi = datasets.CIFAR10(
        root=VERI_KLASORU,
        train=True,
        download=False,
        transform=DONUSUM
    )

    # CIFAR-10 test veri seti
    test_verisi = datasets.CIFAR10(
        root=VERI_KLASORU,
        train=False,
        download=False,
        transform=DONUSUM
    )

    # Sinif etiketleri
    etiketler = np.array(egitim_verisi.targets)

    # 45.000 egitim, 5.000 dogrulama
    egitim_indeksleri, dogrulama_indeksleri = train_test_split(
        np.arange(len(egitim_verisi)),
        test_size=5000,
        random_state=TOHUM,
        stratify=etiketler
    )

    # Secilen egitim veri orani
    if veri_orani == 1.0:
        secilen_indeksler = egitim_indeksleri

    else:
        secilen_indeksler, _ = train_test_split(
            egitim_indeksleri,
            train_size=veri_orani,
            random_state=seed,
            stratify=etiketler[egitim_indeksleri]
        )

    # Alt veri setleri
    egitim_alt_verisi = Subset(
        egitim_verisi,
        secilen_indeksler
    )

    dogrulama_alt_verisi = Subset(
        egitim_verisi,
        dogrulama_indeksleri
    )

    # Verileri onceden tensore donustur
    def veriyi_hazirla(veri):

        goruntuler = []
        etiket_listesi = []

        for goruntu, etiket in veri:
            goruntuler.append(goruntu)
            etiket_listesi.append(etiket)

        goruntuler = torch.stack(goruntuler)

        etiket_listesi = torch.tensor(
            etiket_listesi,
            dtype=torch.long
        )

        return TensorDataset(
            goruntuler,
            etiket_listesi
        )

    egitim_hazir = veriyi_hazirla(egitim_alt_verisi)
    dogrulama_hazir = veriyi_hazirla(dogrulama_alt_verisi)
    test_hazir = veriyi_hazirla(test_verisi)

    # Egitim verilerinin karistirilmasi icin sabit tohum
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Egitim veri yukleyicisi
    egitim_yukleyici = DataLoader(
        egitim_hazir,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    # Dogrulama veri yukleyicisi
    dogrulama_yukleyici = DataLoader(
        dogrulama_hazir,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Test veri yukleyicisi
    test_yukleyici = DataLoader(
        test_hazir,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(
        f"Egitim goruntu sayisi: {len(egitim_hazir)}",
        flush=True
    )

    print(
        f"Dogrulama goruntu sayisi: {len(dogrulama_hazir)}",
        flush=True
    )

    print(
        f"Test goruntu sayisi: {len(test_hazir)}",
        flush=True
    )

    return (
        egitim_yukleyici,
        dogrulama_yukleyici,
        test_yukleyici
    )
 