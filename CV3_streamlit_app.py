import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import os

# --------------------------------------------------------------------------
# 1. AYARLAR VE SAYFA DÜZENİ
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Flower Classification Project",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Flower Type Classification")
st.markdown("""
This project is developed using Deep Learning methods.
It predicts whether the uploaded flower image is a **Daisy, Dandelion, Rose, Sunflower, or Tulip**.
""")

# --------------------------------------------------------------------------
# 2. KERAS UYUMLULUK SINIFLARI (ÖNEMLİ: EN ÜSTTE TANIMLANMALI)
# Hugging Face (TF 2.x) ve Eğitim Ortamı (Keras 3) farkını çözer.
# --------------------------------------------------------------------------
class FixedDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        # 'quantization_config' parametresi gelirse sil, yoksa hata verir
        if 'quantization_config' in kwargs:
            kwargs.pop('quantization_config')
        super().__init__(*args, **kwargs)

class FixedDropout(tf.keras.layers.Dropout):
    def __init__(self, *args, **kwargs):
        if 'quantization_config' in kwargs:
            kwargs.pop('quantization_config')
        super().__init__(*args, **kwargs)

# --------------------------------------------------------------------------
# 3. DİNAMİK MODEL YÜKLEME (SRC KLASÖRÜNE ENDEKSLİ)
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    # Bu scriptin (streamlit_app.py) tam dosya yolunu bul
    script_path = os.path.abspath(__file__)
    
    # Bu scriptin içinde bulunduğu klasörü bul (Yani 'src' klasörü)
    script_dir = os.path.dirname(script_path)
    
    # Modeli script ile AYNI klasörde ara
    model_path = os.path.join(script_dir, 'DL_trained_model.h5')
    
    # Hata ayıklama için yolu yazdır (Gerekirse comment'i açın)
    # st.write(f"Model aranıyor: {model_path}")

    if not os.path.exists(model_path):
        st.error(f"🚨 Model file not found at: {model_path}")
        st.warning("Please ensure 'DL_trained_model.h5' is in the same folder as 'streamlit_app.py'.")
        return None

    try:
        # Modeli özel katmanları tanıtarak yükle
        model = tf.keras.models.load_model(
            model_path, 
            custom_objects={'Dense': FixedDense, 'Dropout': FixedDropout},
            compile=False 
        )
        return model
    except Exception as e:
        st.error(f"🚨 Error loading model: {e}")
        return None

# Modeli Yükle
model = load_model()

# --------------------------------------------------------------------------
# 4. TAHMİN VE ARAYÜZ MANTIĞI
# --------------------------------------------------------------------------
class_names = ['Daisy', 'Dandelion', 'Rose', 'Sunflower', 'Tulip']

st.header("Upload an Image")
file = st.file_uploader("Please upload a flower photo (jpg, png, jpeg)", type=["jpg", "png", "jpeg"])

def import_and_predict(image_data, model):
    # Modeli eğittiğiniz boyuta getir (180x180)
    size = (180, 180)
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    img = np.asarray(image)
    
    # Boyut ekle (Batch dimension): (180, 180, 3) -> (1, 180, 180, 3)
    img_reshape = img[np.newaxis, ...]
    
    prediction = model.predict(img_reshape)
    return prediction

if file is not None:
    # Resmi Göster
    image = Image.open(file)
    # Yeni Streamlit sürümü için 'use_container_width' kullanıyoruz
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    if model is not None:
        if st.button("Predict"):
            with st.spinner('Model is predicting...'):
                try:
                    predictions = import_and_predict(image, model)
                    score = tf.nn.softmax(predictions[0])
                    
                    predicted_class_idx = np.argmax(score)
                    confidence = 100 * np.max(score)
                    predicted_class = class_names[predicted_class_idx]
                    
                    st.success(f"Prediction: **{predicted_class}**")
                    st.info(f"Confidence Score: **%{confidence:.2f}**")
                    
                    st.subheader("Probability Distribution")
                    # Grafik çiz
                    probs = {name: float(s) for name, s in zip(class_names, score)}
                    st.bar_chart(probs)
                    
                except Exception as e:
                    st.error(f"An error occurred during prediction: {e}")
    else:
        st.error("Model could not be loaded, please check the logs.")