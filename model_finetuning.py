import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# 1. Veri Yükleme (İlk aşamadaki ayarların aynısı)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)
train_data = train_datagen.flow_from_directory(
    "dataset/train", target_size=(224, 224), batch_size=32, 
    class_mode='categorical', subset='training'
)

valid_data = train_datagen.flow_from_directory(
    "dataset/train", target_size=(224, 224), batch_size=32, 
    class_mode='categorical', subset='validation'
)

# 2. Kaydedilen Modeli Çağırma
print("\nBir önceki aşamanın şampiyon modeli yükleniyor...")
model = tf.keras.models.load_model("en_iyi_model.keras")

# 3. Fine-Tuning (İnce Ayar) Konfigürasyonu
# İçerideki 'densenet201' isimli ana katmanı buluyoruz
base_model = model.get_layer("densenet201")

# Önce tüm kilidi açıyoruz
base_model.trainable = True 

# Modelin genel görme yeteneğini bozmamak için, sondan 50 katman HARİÇ 
# diğer tüm alt katmanları tekrar eğitime kapatıyoruz.
for layer in base_model.layers[:-50]:
    layer.trainable = False

# 4. Modeli Çok Düşük Bir Öğrenme Oranıyla Tekrar Derleme
model.compile(
    loss='categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Öğrenme hızı 100 kat düşürüldü!
    metrics=['accuracy']
)

print("\nFine-Tuning İçin Model Özeti (Trainable parametre sayısındaki artışa dikkat edin):")
model.summary()

# 5. Güvenlik Ağları (Yeni model ismiyle kaydediyoruz)
callbacks_listesi = [
    ModelCheckpoint("nihai_finetuned_model.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=4, verbose=1, restore_best_weights=True)
]

# 6. Hassas Eğitimi Başlatma
print("\n--- Fine-Tuning Eğitimi Başlıyor ---")
history_fine = model.fit(
    train_data,
    epochs=10, # 10 tur daha hassas eğitim yapıyoruz
    validation_data=valid_data,
    callbacks=callbacks_listesi
)

# 7. İnce Ayar Sonuçlarını Görselleştirme
def grafik_ciz(history):
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(accuracy))
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, accuracy, label='Eğitim Başarısı')
    plt.plot(epochs_range, val_accuracy, label='Doğrulama Başarısı')
    plt.legend(loc='lower right')
    plt.title('Fine-Tuning Başarı Grafiği')
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Eğitim Kaybı')
    plt.plot(epochs_range, val_loss, label='Doğrulama Kaybı')
    plt.legend(loc='upper right')
    plt.title('Fine-Tuning Kayıp Grafiği')
    plt.show()

grafik_ciz(history_fine) 



