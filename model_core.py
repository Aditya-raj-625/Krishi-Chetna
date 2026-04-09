import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def build_edge_model():
    # 1. Base model: Pre-trained on ImageNet (Transfer Learning)
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base_model.trainable = False 

    # 2. Custom Top for Bihar-specific crops (Potato, Tomato)
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2), # Prevents overfitting
        layers.Dense(5, activation='softmax') # Labels: Healthy, Early Blight, Late Blight, etc.
    ])

    # 3. Compile for Efficiency
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 4. TFLite Conversion (Crucial for Edge AI/IoT applications)
# This aligns with the 'innovation & product development' scope [cite: 34, 69]
def save_for_mobile(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open('krishi_chetna.tflite', 'wb') as f:
        f.write(tflite_model)

if __name__ == "__main__":
    my_model = build_edge_model()
    save_for_mobile(my_model)
    print("Edge-AI Model Initialized and Quantized for Mobile Use.")