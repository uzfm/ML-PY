import tkinter as tk
from tkinter import filedialog
import tensorflow as tf
import tf2onnx
import os
import onnx
from colorama import init, Fore, Style


def load_and_convert_model(file_path, Device = "X"):
    root = None
    try:
        # Діалог потрібен тільки якщо шлях не передано явно
        if file_path is None:
            root = tk.Tk()
            root.withdraw()
            file_path = filedialog.askopenfilename(
                title="Please select a model",
                filetypes=[("Keras Model", "*.keras"), ("H5 Model", "*.h5")]
            )

        if not file_path:
            print(f"{Fore.RED} Model not selected {Style.RESET_ALL}")
            return

        # Завантаження моделі
        model = tf.keras.models.load_model(file_path)

        # Визначаємо директорію моделі
        model_directory = os.path.dirname(file_path)

        # Змінюємо підпис вхідних даних відповідно до вашої моделі
        input_signature = [tf.TensorSpec([None, model.input_shape[1], model.input_shape[2], model.input_shape[3]], tf.float32, name = Device)]

        # Конвертація моделі в ONNX
        onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature, opset=13)

        # Шлях для збереження ONNX моделі в ту ж директорію
        save_path = os.path.join(model_directory, "model.onnx")

        # Збереження моделі в форматі ONNX
        onnx.save_model(onnx_model, save_path)
        print(f"{Fore.GREEN} ONIX model saved. PATH {save_path}  {Style.RESET_ALL}")
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

#Викликаємо функцію конвертування в ONNX
#load_and_convert_model(None)
