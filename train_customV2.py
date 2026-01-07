import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import time
import copy
import random
import numpy as np

# Veri indirme modülümüz
try:
    from data_install import download_data
except ImportError:
    print(" data_install.py bulunamadı!")
    exit()


# --- YENİ NESİL MODEL: STEELNET V2 ---
class CustomSteelNetV2(nn.Module):
    def __init__(self, num_classes=6):
        super(CustomSteelNetV2, self).__init__()

        # Helper function for conv blocks
        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.1, inplace=True),  # Leaky ReLU farkı
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        # 1. Blok (3 -> 32)
        self.block1 = conv_block(3, 32)
        # 2. Blok (32 -> 64)
        self.block2 = conv_block(32, 64)
        # 3. Blok (64 -> 128)
        self.block3 = conv_block(64, 128)
        # 4. Blok (128 -> 256)
        self.block4 = conv_block(128, 256)
        # 5. Blok (256 -> 512) - YENİ KATMAN (Derinlik arttı)
        self.block5 = conv_block(256, 512)

        # Global Average Pooling (Flatten yerine)
        # Resim boyutu ne olursa olsun (1, 1) boyutuna indirir.
        # Bu, parametre sayısını devasa oranda düşürür ve ezberlemeyi önler.
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Sınıflandırıcı
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),  # Güçlü dropout
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def train_custom_v2():
    set_seed(42)  # Adil karşılaştırma için aynı seed
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" SteelNet V2 (Gelişmiş Custom) Eğitiliyor... Cihaz: {DEVICE}")

    # AYARLAR
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 25  # Model derinleştiği için biraz daha uzun süre verelim
    IMG_SIZE = 224

    # Augmentation (V1 ile aynı şartlarda yarışsın diye aynı tutuyoruz)
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Ekstra zorluk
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

    # Model V2
    model = CustomSteelNetV2(num_classes=len(full_dataset.classes))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    # AdamW ile daha stabil eğitim
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)

    since = time.time()
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    history = {'train_loss': [], 'val_acc': []}

    print(f" Eğitim Başladı ({EPOCHS} Epoch)")
    for epoch in range(EPOCHS):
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
                history['val_acc'].append(epoch_acc.item())
                scheduler.step(epoch_loss)  # Loss'a göre LR düşür

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    # Anlık kayıt
                    torch.save(best_model_wts, 'model_Custom_CNN_V2.pth')

        print(f"Epoch {epoch + 1}/{EPOCHS} - Val Acc: {history['val_acc'][-1]:.4f}")

    time_elapsed = time.time() - since
    print(f'\n SteelNet V2 Eğitimi Tamamlandı.')
    print(f'   Önceki Custom Model (V1): ~%89.8')
    print(f'   Yeni Custom Model (V2):   %{best_acc * 100:.2f}')

    torch.save(best_model_wts, 'model_Custom_CNN_V2.pth')


if __name__ == "__main__":
    train_custom_v2()