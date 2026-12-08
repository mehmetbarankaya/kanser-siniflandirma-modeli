import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

# 1. Eğitilmiş Nihai Modeli Yükleme
print("Eğitilmiş model yükleniyor...")
model = tf.keras.models.load_model("nihai_finetuned_model.keras")
print("Model başarıyla yüklendi!\n")

# Sınıfların isimlerini tanımlıyoruz (Klasör isimleriyle aynı olmak zorunda)
siniflar = ['glioma', 'meningioma', 'notumor', 'pituitary']

def tahmin_ve_gorsellestir(hedef_dizin):
    # Test klasöründen rastgele bir sınıf (örneğin 'pituitary') ve 
    # o sınıfın içinden rastgele bir MRI görüntüsü seçiyoruz.
    rastgele_sinif = random.choice(siniflar)
    sinif_yolu = os.path.join(hedef_dizin, rastgele_sinif)
    rastgele_resim = random.choice(os.listdir(sinif_yolu))
    resim_yolu = os.path.join(sinif_yolu, rastgele_resim)

    # Resmi modelin okuyabileceği (224x224) formata getiriyoruz
    resim = load_img(resim_yolu, target_size=(224, 224))
    resim_array = img_to_array(resim)
    resim_array = np.expand_dims(resim_array, axis=0)
    resim_array = resim_array / 255.0  # Normalize (0 ile 1 arasına çekme)

    # 2. Modelden Tahmin İsteme
    tahmin_sonucu = model.predict(resim_array, verbose=0)
    tahmin_edilen_indeks = np.argmax(tahmin_sonucu, axis=1)[0]
    tahmin_edilen_sinif = siniflar[tahmin_edilen_indeks]
    tahmin_guveni = np.max(tahmin_sonucu) * 100

    # 3. Sonuçları Görselleştirme (Sunum için harika materyal)
    plt.figure(figsize=(12, 5))
    
    # Sol Taraf: MRI Görüntüsü
    plt.subplot(1, 2, 1)
    plt.imshow(resim)
    plt.axis("off")
    # Gerçek sınıf ile tahmin edilen sınıf aynıysa başlık yeşil, farklıysa kırmızı olsun
    renk = "green" if rastgele_sinif == tahmin_edilen_sinif else "red"
    plt.title(f"Gerçek Durum: {rastgele_sinif}\nModel Tahmini: {tahmin_edilen_sinif}\nEminlik: %{tahmin_guveni:.2f}", color=renk)

    # Sağ Taraf: İhtimallerin Çubuk Grafiği
    plt.subplot(1, 2, 2)
    y_pos = np.arange(len(siniflar))
    # Yüzdelik ihtimalleri grafiğe döküyoruz
    plt.barh(y_pos, tahmin_sonucu[0], align='center', color='skyblue')
    plt.yticks(y_pos, siniflar)
    plt.xlabel('İhtimal (Probability)')
    plt.title('Modelin Sınıflandırma İhtimalleri')
    plt.xlim(0, 1) # X ekseni 0 ile 1 (%100) arasında olsun
    plt.gca().invert_yaxis()  # En yüksek ihtimali üstte göstermek için listeyi ters çevir

    plt.tight_layout()
    plt.show()

# Kodu her çalıştırdığımızda 3 farklı resim test edelim
for _ in range(3):
    tahmin_ve_gorsellestir("dataset/test")

