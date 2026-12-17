
import torch
import torch.nn as nn


class CNNModel(nn.Module):
    def __init__(self, kanal_listesi):
        super().__init__()

        katmanlar = []
        giris_kanali = 3

        # Evrisim ve havuzlama katmanlarini olustur
        for kanal in kanal_listesi:
            katmanlar.extend([
                nn.Conv2d(
                    giris_kanali,
                    kanal,
                    kernel_size=3,
                    padding=1
                ),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2)
            ])

            giris_kanali = kanal

        # Ozellik haritasini tum modeller icin 2x2 boyutuna getir
        self.ozellik_cikarici = nn.Sequential(
            *katmanlar,
            nn.AdaptiveAvgPool2d((2, 2))
        )

        # Siniflandirici katmanlar
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),
            nn.Linear(kanal_listesi[-1] * 2 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.ozellik_cikarici(x)
        x = self.siniflandirici(x)
        return x


# Kucuk CNN: 2 evrisim blogu
def kucuk_cnn():
    return CNNModel([32, 64])


# Orta CNN: 3 evrisim blogu
def orta_cnn():
    return CNNModel([32, 64, 128])


# Derin CNN: 4 evrisim blogu
def derin_cnn():
    return CNNModel([32, 64, 128, 256])


# Egitilebilir parametre sayisini hesapla
def parametre_sayisi(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
