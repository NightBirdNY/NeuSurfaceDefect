# data_install.py
import kagglehub
import os


def download_data():
    """
    Veriyi indirir ve yolunu döndürür.
    """
    print("⬇️ Veri seti kontrol ediliyor (Kagglehub)...")
    # Bu komut veri yoksa indirir, varsa önbellekteki yolunu verir.
    path = kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database")

    print(f"✅ Veri seti hazır: {path}")

    # NEU-DET alt klasör kontrolü
    dataset_path = os.path.join(path, "NEU-DET")
    if not os.path.exists(dataset_path):
        dataset_path = path

    return dataset_path


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırılırsa indirmeyi yap ve yolu göster
    data_path = download_data()
    print(f"Bunu kopyalamana gerek yok, diğer kodlar otomatik bulacak.")