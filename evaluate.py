import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
import time
import pandas as pd

try:
    from data_install import download_data
    # Custom modeli burada da tanımlamalıyız veya import etmeliyiz
    # Basitlik olsun diye sınıfı buraya da ekliyoruz (veya train_custom'dan import edebilirsin)
    from train_custom import CustomSteelNet
except ImportError:
    print("⚠️ Gerekli dosyalar (data_install.py veya train_custom.py) bulunamadı!")
    # Eğer import çalışmazsa sınıf tanımını buraya yapıştırabilirsin.
    exit()


def evaluate_all():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 224
    BATCH_SIZE = 32

    # 1. TEST VERİSİ
    base_path = download_data()
    data_dir = os.path.join(base_path, "train", "images")

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(data_dir, transform=test_transform)
    class_names = full_dataset.classes

    # Split (Aynı Seed ile!)
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.seed(42)  # Numpy seed
    np.random.shuffle(indices)

    split_train = int(0.7 * total_size)
    split_val = int(0.15 * total_size)
    test_indices = indices[split_train + split_val:]

    test_subset = torch.utils.data.Subset(full_dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"📊 Test Verisi: {len(test_subset)} resim")

    # --- MODELLERİ YÜKLE ---
    models_dict = {}

    # Model 1: ResNet Improved (Transfer Learning)
    if os.path.exists("model_Improved_Model.pth"):
        print("1️⃣ ResNet (Improved) yükleniyor...")
        resnet = models.resnet18(weights=None)
        resnet.fc = nn.Linear(resnet.fc.in_features, len(class_names))
        resnet.load_state_dict(torch.load("model_Improved_Model.pth"))
        resnet = resnet.to(DEVICE)
        resnet.eval()
        models_dict["ResNet (Transfer)"] = resnet
    else:
        print("⚠️ model_Improved_Model.pth bulunamadı!")

    # Model 2: Custom CNN (From Scratch)
    if os.path.exists("model_Custom_CNN.pth"):
        print("2️⃣ Custom CNN (SteelNet) yükleniyor...")
        custom = CustomSteelNet(num_classes=len(class_names))
        custom.load_state_dict(torch.load("model_Custom_CNN.pth"))
        custom = custom.to(DEVICE)
        custom.eval()
        models_dict["Custom CNN (Scratch)"] = custom
    else:
        print("⚠️ model_Custom_CNN.pth bulunamadı!")

    if not models_dict:
        print("❌ Test edilecek model bulunamadı!")
        return

    # --- KARŞILAŞTIRMA DÖNGÜSÜ ---
    results = []

    for model_name, model in models_dict.items():
        all_preds = []
        all_labels = []
        times = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                start = time.time()
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                end = time.time()

                times.append((end - start) / inputs.size(0))
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds) * 100
        avg_time = np.mean(times) * 1000  # ms cinsinden

        print(f"\n🔹 {model_name} Sonuçları:")
        print(f"   Accuracy: %{acc:.2f}")
        print(f"   Inference Time: {avg_time:.2f} ms")

        results.append({
            "Model": model_name,
            "Accuracy (%)": acc,
            "Time (ms)": avg_time
        })

        # Sadece ResNet için veya en iyi model için Confusion Matrix çizelim
        if "ResNet" in model_name:
            cm = confusion_matrix(all_labels, all_preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
            plt.title(f'Confusion Matrix - {model_name}')
            plt.tight_layout()
            plt.savefig(f"cm_{model_name.replace(' ', '_')}.png")

    # --- SONUÇ TABLOSU ---
    df = pd.DataFrame(results)
    print("\n🏆 FİNAL KARŞILAŞTIRMA TABLOSU")
    print(df)

    # Tabloyu kaydet
    df.to_csv("model_comparison_results.csv", index=False)


if __name__ == "__main__":
    evaluate_all()