import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# 1. Veri Yolları ve Parametreler
ana_dizin = "dataset"
train_yolu = os.path.join(ana_dizin, "train")
test_yolu = os.path.join(ana_dizin, "test")

# Görüntüleri modelin beklediği boyuta getiriyoruz (DenseNet için 224x224 idealdir)
RESIM_BOYUTU = (224, 224)
BATCH_SIZE = 32

# 2. Veri Hazırlama (Data Preprocessing)
# valid klasörünü manuel oluşturmadığımız için %20'lik kısmı Keras'ın otomatik ayırmasını sağlıyoruz.
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

print("Eğitim verileri yükleniyor...")
train_data = train_datagen.flow_from_directory(
    train_yolu,
    target_size=RESIM_BOYUTU,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training' # Verinin %80'i eğitim için
)

print("\nDoğrulama (Validation) verileri yükleniyor...")
valid_data = train_datagen.flow_from_directory(
    train_yolu,
    target_size=RESIM_BOYUTU,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation' # Verinin %20'si doğrulama için
)

# 3. Transfer Learning - Ana Modeli Yükleme
print("\nDenseNet201 Modeli yükleniyor...")
# Hocanın önerdiği DenseNet201'i ImageNet ağırlıklarıyla indiriyoruz.
base_model = tf.keras.applications.DenseNet201(
    weights='imagenet',
    include_top=False, # Kendi sınıflandırıcımızı ekleyeceğimiz için orijinal tepesini atıyoruz
    input_shape=(224, 224, 3)
)

# İlk aşamada önceden öğrenilmiş özellikleri bozmamak için modelin ağırlıklarını donduruyoruz
base_model.trainable = False

# 4. Kendi Sınıflandırma Katmanlarımızı (Classifier) Ekliyoruz
inputs = tf.keras.Input(shape=(224, 224, 3), name="Giris_Katmani")
x = base_model(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D(name="Havuzlama_Katmani")(x)

# 4 sınıfımız var: glioma, meningioma, notumor, pituitary
outputs = tf.keras.layers.Dense(4, activation='softmax', name="Cikis_Katmani")(x)

model = tf.keras.Model(inputs, outputs)

# 5. Modeli Derleme (Compile)
model.compile(
    loss='categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=['accuracy']
)

print("\nModel Özeti:")
model.summary()

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# 6. Callbacks (Güvenlik Ağları) Tanımlamaları
# Hocanın projesinde özellikle beklediği yapılar:
callbacks_listesi = [
    # Sadece en yüksek doğruluk (accuracy) oranına sahip modeli kaydeder
    ModelCheckpoint("en_iyi_model.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
    
    # Modelin gelişimi durursa öğrenme hızını düşürerek daha ince detaylara odaklanmasını sağlar
    ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=3, verbose=1, min_lr=1e-6),
    
    # Model ezberlemeye (overfitting) başlarsa eğitimi erken durdurur
    EarlyStopping(monitor="val_accuracy", patience=5, verbose=1, restore_best_weights=True)
]

# 7. Modelin Eğitilmesi
EPOCHS = 10 # İlk aşama transfer learning için 10 tur yeterlidir.
print("\n--- Model Eğitimi Başlıyor ---")

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=valid_data,
    callbacks=callbacks_listesi
)

# 8. Başarı ve Kayıp Grafiklerinin Çizdirilmesi
# Bu grafikleri proje raporuna ekleyeceğiz.
def grafik_ciz(history):
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(accuracy))
    
    plt.figure(figsize=(12, 5))
    
    # Doğruluk (Accuracy) Grafiği
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, accuracy, label='Eğitim Başarısı (Train Acc)')
    plt.plot(epochs_range, val_accuracy, label='Doğrulama Başarısı (Val Acc)')
    plt.legend(loc='lower right')
    plt.title('Eğitim ve Doğrulama Başarısı')
    
    # Kayıp (Loss) Grafiği
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Eğitim Kaybı (Train Loss)')
    plt.plot(epochs_range, val_loss, label='Doğrulama Kaybı (Val Loss)')
    plt.legend(loc='upper right')
    plt.title('Eğitim ve Doğrulama Kaybı')
    
    plt.show()

print("\nEğitim tamamlandı. Grafikler ekrana yansıtılıyor...")
grafik_ciz(history) 

