import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os
import time
import copy
import random
import numpy as np

try:
    from data_install import download_data
except ImportError:
    print("⚠️ data_install.py bulunamadı!")
    exit()


# --- ÖZGÜN MODEL MİMARİSİ (STEELNET) ---
class CustomSteelNet(nn.Module):
    def __init__(self, num_classes=6):
        super(CustomSteelNet, self).__init__()

        # 1. Blok: Giriş -> 32 Filtre
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # Boyut yarıya iner (112x112)

            # 2. Blok: 32 -> 64 Filtre
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # (56x56)

            # 3. Blok: 64 -> 128 Filtre
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # (28x28)

            # 4. Blok: 128 -> 256 Filtre
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # (14x14)
        )

        # Sınıflandırıcı (Classifier)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),  # Overfitting engellemek için
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def train_custom():
    set_seed(42)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Custom CNN (SteelNet) Eğitiliyor... Cihaz: {DEVICE}")

    # AYARLAR
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 20
    IMG_SIZE = 224

    # Veri Hazırlığı
    # Custom modelde de Augmentation kullanalım ki ResNet ile adil yarışsın
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    base_path = download_data()
    data_dir = os.path.join(base_path, "train", "images")

    full_dataset = datasets.ImageFolder(data_dir)
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.shuffle(indices)

    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]

    train_dataset = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=train_transforms), train_indices)
    val_dataset = torch.utils.data.Subset(datasets.ImageFolder(data_dir, transform=val_transforms), val_indices)

    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
        'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    }

    # Model Kurulumu
    model = CustomSteelNet(num_classes=len(full_dataset.classes))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Custom model sıfırdan öğrendiği için bazen learning rate'i düşürmek gerekir
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4, verbose=True)

    since = time.time()
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        # print(f'Epoch {epoch+1}/{EPOCHS}')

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

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            if phase == 'val':
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch + 1} - Val Acc: {history['val_acc'][-1]:.4f}")

    time_elapsed = time.time() - since
    print(f'✅ Custom CNN Eğitimi Tamamlandı. En iyi Acc: {best_acc:.4f}')

    torch.save(best_model_wts, 'model_Custom_CNN.pth')

    # Custom modelin yapısını kaydetmiyoruz (kodda var), sadece ağırlıklarını
    return history


if __name__ == "__main__":
    train_custom()