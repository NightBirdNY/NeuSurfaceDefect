import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

# Modülleri içe aktar
try:
    from data_install import download_data


    # Custom V1 sınıfı (Eğer train_custom.py varsa oradan, yoksa buraya kopyala)
    # Hata almamak için sınıfları burada tekrar tanımlıyorum (Garanti olsun)

    # V1 Mimarisi
    class CustomSteelNet(nn.Module):
        def __init__(self, num_classes=6):
            super(CustomSteelNet, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.5), nn.Linear(256 * 14 * 14, 512),
                nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_classes)
            )

        def forward(self, x):
            return self.classifier(self.features(x))


    # V2 Mimarisi (SteelNet V2)
    class CustomSteelNetV2(nn.Module):
        def __init__(self, num_classes=6):
            super(CustomSteelNetV2, self).__init__()

            def conv_block(in_c, out_c):
                return nn.Sequential(
                    nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2)
                )

            self.block1 = conv_block(3, 32)
            self.block2 = conv_block(32, 64)
            self.block3 = conv_block(64, 128)
            self.block4 = conv_block(128, 256)
            self.block5 = conv_block(256, 512)
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Linear(512, 256), nn.LeakyReLU(0.1),
                nn.Dropout(0.5), nn.Linear(256, num_classes)
            )

        def forward(self, x):
            x = self.block5(self.block4(self.block3(self.block2(self.block1(x)))))
            return self.classifier(self.global_pool(x))

except ImportError:
    print("Gerekli modüller eksik!")
    exit()


def evaluate_final():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Final Değerlendirme Başlıyor... ({DEVICE})")

    # 1. TEST VERİSİ
    base_path = download_data()
    data_dir = os.path.join(base_path, "train", "images")
    IMG_SIZE = 224

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(data_dir, transform=test_transform)
    class_names = full_dataset.classes

    # Aynı Split
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.seed(42)
    np.random.shuffle(indices)

    test_indices = indices[int(0.85 * total_size):]  # Son %15
    test_subset = torch.utils.data.Subset(full_dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False)  # Batch 1 ile saf hız ölçümü

    print(f"📊 Test Görüntü Sayısı: {len(test_subset)}")

    # 2. MODELLERİ YÜKLE
    models_list = []

    # A) ResNet
    if os.path.exists("model_Improved_Model.pth"):
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(class_names))
        m.load_state_dict(torch.load("model_Improved_Model.pth"))
        models_list.append(("ResNet (Transfer)", m))

    # B) Custom V1
    if os.path.exists("model_Custom_CNN.pth"):
        m = CustomSteelNet(len(class_names))
        m.load_state_dict(torch.load("model_Custom_CNN.pth"))
        models_list.append(("Custom V1 (Basic)", m))

    # C) Custom V2 (YENİ)
    if os.path.exists("model_Custom_CNN_V2.pth"):
        m = CustomSteelNetV2(len(class_names))
        m.load_state_dict(torch.load("model_Custom_CNN_V2.pth"))
        models_list.append(("SteelNet V2 (Advanced)", m))

    # 3. TEST DÖNGÜSÜ
    results = []

    for name, model in models_list:
        model = model.to(DEVICE)
        model.eval()

        preds = []
        true_labels = []
        times = []

        # Isınma turları (GPU wake-up)
        dummy = torch.randn(1, 3, 224, 224).to(DEVICE)
        for _ in range(10): _ = model(dummy)

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(DEVICE)

                # Süre Başlat (Senkronize et ki GPU gecikmesi dahil olmasın)
                if torch.cuda.is_available(): torch.cuda.synchronize()
                start = time.time()

                outputs = model(inputs)
                _, p = torch.max(outputs, 1)

                if torch.cuda.is_available(): torch.cuda.synchronize()
                end = time.time()

                times.append((end - start) * 1000)  # ms cinsinden
                preds.extend(p.cpu().numpy())
                true_labels.extend(labels.numpy())

        acc = accuracy_score(true_labels, preds) * 100
        avg_time = np.mean(times)
        fps = 1000 / avg_time

        print(f"🔹 {name:20s} | Acc: %{acc:.2f} | Time: {avg_time:.2f} ms | FPS: {fps:.0f}")

        results.append({
            "Model": name,
            "Accuracy (%)": acc,
            "Time (ms)": avg_time,
            "FPS": fps
        })

        # SteelNet V2'nin Confusion Matrix'ini kaydet (Rapora bunu koyalım, havalı durur)
        if "V2" in name:
            cm = confusion_matrix(true_labels, preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=class_names, yticklabels=class_names)
            plt.title(f'Confusion Matrix - {name}')
            plt.tight_layout()
            plt.savefig("cm_SteelNet_V2.png")

    # CSV Kaydet
    df = pd.DataFrame(results)
    df.to_csv("final_report_table.csv", index=False)
    print("\n🏆 TÜM SONUÇLAR KAYDEDİLDİ (final_report_table.csv)")
    print(df)


if __name__ == "__main__":
    evaluate_final()