# dataset_check.py
import os
import glob
import cv2
import matplotlib.pyplot as plt

# BURASI ÖNEMLİ: Diğer dosyadan fonksiyonu çağırıyoruz!
# Böylece path otomatik geliyor.
try:
    from data_install import download_data
except ImportError:
    print("⚠️ UYARI: 'data_install.py' dosyası bulunamadı!")
    print("Lütfen iki dosyanın da aynı klasörde olduğundan emin ol.")
    exit()


def visualize_dataset():
    # 1. Yolu diğer dosyadan al (İndirme yapmaz, sadece yolu getirir)
    base_path = download_data()

    # Görsellerin olduğu ana klasör
    train_images_path = os.path.join(base_path, "train", "images")

    print(f"🖼️ Görselleştirme başlatılıyor: {train_images_path}")

    class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

    plt.figure(figsize=(15, 8))
    plt.suptitle("NEU Surface Defect Veri Seti Örnekleri", fontsize=16)

    found_any = False

    for i, class_name in enumerate(class_names):
        # Dinamik arama (Hem klasörlü hem düz yapıyı destekler)
        search_patterns = [
            os.path.join(train_images_path, class_name, "*.jpg"),
            os.path.join(train_images_path, f"{class_name}*.jpg")
        ]

        images = []
        for pattern in search_patterns:
            images = glob.glob(pattern)
            if images: break

        if images:
            found_any = True
            img_path = images[0]
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.subplot(2, 3, i + 1)
            plt.imshow(img, cmap='gray')
            plt.title(class_name.replace('_', ' ').title(), fontsize=12)
            plt.axis("off")
        else:
            print(f"❌ {class_name} sınıfı için örnek bulunamadı.")

    if found_any:
        plt.tight_layout()
        save_name = "dataset_ornekleri.png"
        plt.savefig(save_name)
        print(f"✅ Grafik '{save_name}' olarak kaydedildi.")
        plt.show()


if __name__ == "__main__":
    visualize_dataset()