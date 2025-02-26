import tkinter as tk
from tkinter import filedialog
import tensorflow as tf
import tf2onnx
import os
import onnx

def load_and_convert_model():
    # Створення головного вікна (не буде відображатися)
    root = tk.Tk()
    root.withdraw()  # Приховуємо основне вікно

    # Вибір моделі через діалогове вікно
    file_path = filedialog.askopenfilename(
        title="Оберіть модель", 
        filetypes=[("Keras Model", "*.keras"), ("H5 Model", "*.h5")]
    )
    
    if not file_path:
        print("Модель не обрана!")
        return

    # Завантаження моделі
    model = tf.keras.models.load_model(file_path)
    
    # Визначаємо директорію моделі
    model_directory = os.path.dirname(file_path)
    
    # Змінюємо підпис вхідних даних відповідно до вашої моделі
    input_signature = [tf.TensorSpec([None, 100, 100, 3], tf.float32, name='x')]
    
    # Конвертація моделі в ONNX
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature, opset=13)

    # Шлях для збереження ONNX моделі в ту ж директорію
    save_path = os.path.join(model_directory, "model.onnx")

    # Збереження моделі в форматі ONNX
    onnx.save_model(onnx_model, save_path)
    print(f"Модель успішно збережена: {save_path}")

# Викликаємо функцію
load_and_convert_model()
