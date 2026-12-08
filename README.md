# Beyin Tümörü (Kanser) Sınıflandırma Modeli

Kaggle Brain Tumor MRI Dataset üzerinde transfer öğrenme (DenseNet201) ve veri çoğaltma (data augmentation) teknikleri kullanılarak geliştirilen 4 sınıflı medikal görüntü sınıflandırma çalışması.

## Proje Özeti ve Metodoloji
* **Model Mimarisi:** TensorFlow / Keras tabanlı **DenseNet201** transfer öğrenme mimarisi.
* **Veri Ön İşleme ve Veri Çoğaltma:** Görüntü normalizasyonu ve `ImageDataGenerator` kullanılarak yaklaşık 5.600 MRI görüntüsü üzerinde veri çoğaltma (data augmentation) işlemleri uygulandı.
* **Değerlendirme Metrikleri:** Model performansı `accuracy`, `val_accuracy`, `loss`, `precision`, `recall`, `F1-score` ve `ROC-AUC` metrikleri üzerinden analiz edildi.

## Dosya Yapısı
* `model_egitimi.py`: Veri ön işleme, veri çoğaltma ve DenseNet201 taban modelinin ilk eğitim aşaması.
* `model_finetuning.py`: Eğitilen DenseNet201 katmanlarının ince ayar (fine-tuning) süreci.
* `model_test.py`: Nihai modelin test seti üzerinde değerlendirilmesi ve metrik hesaplamaları.
* `docs/`: Proje teknik raporu (`Proje_Raporu.pdf`).
* `requirements.txt`: Gerekli Python kütüphaneleri.

## Veri Seti ve Model Ağırlıkları
* **Veri Seti:** Dosya boyutu sınırları nedeniyle ham görüntüler repoya dahil edilmemiştir. Kullanılan veri setine Kaggle üzerinden [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) sayfasından ulaşılabilir.
* **Kullanım:** Veri setini indirip proje ana dizininde `dataset/` klasörü altına yerleştirdikten sonra eğitim scriptini çalıştırabilirsiniz.

## Kullanılan Teknolojiler
* Python, TensorFlow, Keras
* NumPy, Matplotlib, scikit-learn


## Kurulum ve Çalıştırma
```bash
git clone https://github.com/mehmetbarankaya/kanser-siniflandirma-modeli.git
cd kanser-siniflandirma-modeli
pip install -r requirements.txt
python model_egitimi.py
python model_finetuning.py
python model_test.py
```
