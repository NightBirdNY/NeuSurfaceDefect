import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import os
import time
import copy
import random
import numpy as np
import matplotlib.pyplot as plt
import json

# Bizim veri indirme modülümüz
try:
    from data_install import download_data
except ImportError:
    print("⚠️ data_install.py bulunamadı!")
    exit()


# --- 1. TEKRARLANABİLİRLİK İÇİN SEED ---
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- 2. EĞİTİM FONKSİYONU (Genel Yapı) ---
def train_experiment(experiment_name, config, dataloaders, dataset_sizes, class_names):
    print(f"\n{'=' * 20}")
    print(f"🧪 DENEY BAŞLIYOR: {experiment_name}")
    print(f"⚙️ Ayarlar: {config}")
    print(f"{'=' * 20}")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Modeli Yükle
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(DEVICE)

    # Optimizer Seçimi
    if config['optimizer'] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    elif config['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-3)

    # Scheduler (Varsa)
    scheduler = None
    if config['scheduler']:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)

    criterion = nn.CrossEntropyLoss()

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    history = {'loss': [], 'acc': [], 'val_loss': [], 'val_acc': [], 'times': []}

    for epoch in range(config['epochs']):
        epoch_start = time.time()
        # print(f'Epoch {epoch+1}/{config["epochs"]}')

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            if phase == 'train':
                history['loss'].append(epoch_loss)
                history['acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

                # En iyi modeli kaydet
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

                # Scheduler güncelle
                if scheduler:
                    scheduler.step(epoch_loss)

        epoch_duration = time.time() - epoch_start
        history['times'].append(epoch_duration)
        print(
            f"Epoch {epoch + 1}/{config['epochs']} - Val Acc: {history['val_acc'][-1]:.4f} - Time: {epoch_duration:.2f}s")

    time_elapsed = time.time() - since
    print(f"✅ {experiment_name} Tamamlandı! En İyi Acc: {best_acc:.4f} | Süre: {time_elapsed:.0f}s")

    # En iyi modeli kaydet
    torch.save(best_model_wts, f"model_{experiment_name}.pth")

    return history, best_acc


# --- 3. ANA AKIŞ VE KARŞILAŞTIRMA ---
def main():
    set_seed(42)  # Sabit Seed

    base_path = download_data()
    data_dir = os.path.join(base_path, "train", "images")
    IMG_SIZE = 224

    # --- AYARLAR (HIPOTEZLER) ---
    # Deney 1: Standart (Referans)
    config_1 = {
        'lr': 0.001,
        'epochs': 15,
        'batch_size': 32,
        'optimizer': 'Adam',
        'scheduler': False,
        'augmentation': False  # Sadece Resize
    }

    # Deney 2: İyileştirilmiş (Önerilen)
    config_2 = {
        'lr': 0.0001,  # Daha hassas
        'epochs': 15,
        'batch_size': 32,
        'optimizer': 'AdamW',  # Daha modern
        'scheduler': True,  # Akıllı hız ayarı
        'augmentation': True  # Veri artırma
    }

    # --- TRANSFORMS ---
    # Ortak Normalizasyon
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # Transform 1 (Basit)
    transform_simple = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        norm
    ])

    # Transform 2 (Gelişmiş - Augmentation)
    transform_augmented = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Metal yansımaları için
        transforms.ToTensor(),
        norm
    ])

    # Veri setini bir kez yükle, indeksleri ayır (Adil karşılaştırma için aynı split!)
    full_dataset = datasets.ImageFolder(data_dir)
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.shuffle(indices)

    split_train = int(0.7 * total_size)
    split_val = int(0.15 * total_size)

    train_idx = indices[:split_train]
    val_idx = indices[split_train: split_train + split_val]
    # Test kısmı şimdilik kalsın, biz train/val karşılaştırıyoruz

    # --- DENEY 1 HAZIRLIK ---
    train_subset_1 = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=transform_simple), train_idx)
    val_subset_1 = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=transform_simple), val_idx)

    loaders_1 = {
        'train': DataLoader(train_subset_1, batch_size=config_1['batch_size'], shuffle=True, num_workers=2),
        'val': DataLoader(val_subset_1, batch_size=config_1['batch_size'], shuffle=False, num_workers=2)
    }
    sizes_1 = {'train': len(train_idx), 'val': len(val_idx)}

    # --- DENEY 2 HAZIRLIK ---
    train_subset_2 = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=transform_augmented), train_idx)
    # Val setine augmentation yapılmaz! Sadece simple transform
    val_subset_2 = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=transform_simple), val_idx)

    loaders_2 = {
        'train': DataLoader(train_subset_2, batch_size=config_2['batch_size'], shuffle=True, num_workers=2),
        'val': DataLoader(val_subset_2, batch_size=config_2['batch_size'], shuffle=False, num_workers=2)
    }
    sizes_2 = {'train': len(train_idx), 'val': len(val_idx)}

    # --- ÇALIŞTIR ---
    classes = full_dataset.classes

    # Deney 1
    hist1, acc1 = train_experiment("Baseline_Model", config_1, loaders_1, sizes_1, classes)

    # Deney 2
    hist2, acc2 = train_experiment("Improved_Model", config_2, loaders_2, sizes_2, classes)

    # --- RAPORLAMA VE GRAFİKLER ---
    print(f"\n🏆 SONUÇ KARŞILAŞTIRMASI")
    print(f"Baseline Acc: {acc1:.4f}")
    print(f"Improved Acc: {acc2:.4f}")
    print(f"Fark: %{(acc2 - acc1) * 100:.2f}")

    # Grafikleri Çiz
    plt.figure(figsize=(14, 5))

    # Accuracy Grafiği
    plt.subplot(1, 2, 1)
    plt.plot(hist1['val_acc'], label=f'Baseline (Max: {acc1:.2f})', linestyle='--')
    plt.plot(hist2['val_acc'], label=f'Improved (Max: {acc2:.2f})', linewidth=2)
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Loss Grafiği
    plt.subplot(1, 2, 2)
    plt.plot(hist1['val_loss'], label='Baseline Loss', linestyle='--')
    plt.plot(hist2['val_loss'], label='Improved Loss', linewidth=2)
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.savefig("karsilastirma_grafigi.png")
    print("📈 Grafik 'karsilastirma_grafigi.png' olarak kaydedildi.")

    # Verileri kaydet (Sonra Confusion matrix vb için lazım olur)
    results = {
        'exp1': hist1, 'exp2': hist2,
        'config1': config_1, 'config2': config_2,
        'classes': classes
    }
    torch.save(results, 'experiment_results.pth')


if __name__ == "__main__":
    main()