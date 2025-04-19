# Приглушити попередження

import logging
logging.getLogger().setLevel(logging.ERROR)
logging.getLogger("tf2onnx").setLevel(logging.ERROR)
logging.getLogger("root").setLevel(logging.ERROR)


import tkinter as tk
from tkinter import filedialog
import tensorflow as tf
import tf2onnx
import os
import onnx
from colorama import init, Fore, Style


def load_and_convert_model(file_path, Device = "X"):

    # Створення головного вікна (не буде відображатися)
    root = tk.Tk()
    root.withdraw()  # Приховуємо основне вікно

    # Вибір моделі через діалогове вікно
    if(file_path == None):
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
    print(f"{Fore.LIGHTGREEN_EX}💾 ONNX model saved. PATH {save_path}  {Style.RESET_ALL}")

#Викликаємо функцію конвертування в ONNX
#load_and_convert_model(None)
