
#import keras.models as layers

#import tensorflow as tf

Labels = []


#print("TensorFlow version:", tf.__version__)
#print("Is GPU available:", tf.config.list_physical_devices('GPU'))
def PredictTest(root_directory,os):
    import time
    import tensorflow as tf
    from tkinter import Tk, filedialog
    import numpy as np
    from PIL import Image
    import os
    import pickle

    #import keras.models as  load_model
    # Відкрийте вікно Tkinter для вибору файлу зображення
    root = Tk()
    root.withdraw()  # Сховати основне вікно Tkinter
    image_path = filedialog.askopenfilename(title="Виберіть зображення")

    # Закрийте вікно Tkinter
    root.destroy()

    # Завантажте навчену модель
    # Отримайте шлях без останнього каталогу
    #parent_directory = os.path.dirname(root_directory)

    # Збережений шлях до моделі
    # Створіть шлях до файлу 'saved_model.pb'
    #model_directory = "C:/Users/HP 850 G6/Desktop/WORK/DataSet/models"
    #model_directory = os.path.join(parent_directory, 'models', 'saved_model.pb')
    global Model
    #Model = load_model(model_directory)
    

    # Завантаження моделі
    # Завантаження та підготовка зображення для передачі в модель
    img = Image.open(image_path)
    img = img.resize((100, 100))  # Змініть розмір до розміру, який використовувався під час навчання моделі
    img_array = np.array(img)  # Перетворення до масиву NumPy
    img_array = np.expand_dims(img_array, axis=0)  # Додавання додаткового розміру для батча

    # Зробіть прогноз
    i=0
    start_time = time.time()
    while i < 10000 :
        predictions = Model.predict(img_array)

    # Виведіть результат

        i +=1
        predicted_label = np.argmax(predictions)

        end_time = time.time()

    print(f"Час передбачення: {(end_time - start_time) * 1000} ms")
    print(f"Прогнозована мітка: {predicted_label}")






def LoadModel(root_directory):
    import time
    import tensorflow as tf
    from tkinter import Tk, filedialog
    import numpy as np
    from PIL import Image
    import os
    import pickle


    global Labels, Model

    try:
        parent_directory = os.path.dirname(root_directory)
        model_directory = os.path.join(parent_directory, 'models')
        data_file_path = os.path.join(model_directory, "Labels.pkl")
        # Отримання останньої папки
        NameModel = os.path.basename(os.path.normpath(root_directory))
        print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
        # Restrict TensorFlow to only use the first GPU
            try:
                tf.config.set_visible_devices(gpus[0], 'GPU')
                logical_gpus = tf.config.list_logical_devices('GPU')
                print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
            except RuntimeError as e:
                # Visible devices must be set before GPUs have been initialized
                print(e)


        # Завантаження міток
        if os.path.exists(data_file_path):
            with open(data_file_path, 'rb') as file:
                Labels = pickle.load(file)

        # Завантаження моделі ці всі види можна використовувати для різних випадків
        #Model = tf.keras.models.load_model(os.path.join(model_directory, "model.h5"))
        Model = tf.keras.models. load_model(os.path.join(model_directory, "model.keras"))
        
        # Перевірка архітектури моделі
        print(f"\033[32m  {Model.summary()} \033[0m")  # Наприклад, ["serving_default"]
  
        #Розмір вхідного зображення
        input_shape = Model.input_shape
        print(f"\033[32m Input image size:({input_shape[1]}X{input_shape[2]}) Colour:{input_shape[3]}  ")
        
        #Кількість класів
        num_classes = Model.output_shape[-1]
        print(f"\033[32m Number of Classes {num_classes} \033[0m")

        #Лейбли класів
        print(f"\033[32m Class Labels {Labels} \033[0m")

        print(f"\033[32m Model Loaded 30m{NameModel} \033[0m")
    except Exception as e:
        raise print(f"\033[31m ERROR: Model Loaded  {e} \033[0m")




def Predict(root_directory,os):
    import time
    import tensorflow as tf
    from tkinter import Tk, filedialog
    import numpy as np
    from PIL import Image
    import os
    import pickle

    global Labels, Model
    image_list = []
    global List_IMG_label 
    List_IMG_label.clear();
    # Отримати останню папку з root_directory
    SamleName = os.path.basename(os.path.normpath(root_directory))

    # Завантаження зображень
    for File in os.listdir(root_directory):
        Img_File = os.path.join(root_directory, File)
        img = Image.open(Img_File)
        img = img.resize((100, 100))  # Змініть розмір, якщо потрібно
        img_array = np.array(img) / 255.0  # Нормалізація
        img_array = np.expand_dims(img_array, axis=0)  # Додайте вимір батчу
        image_list.append(img_array)
        List_IMG_label.append({"Labl": "", "Image": img})

    # Прогноз для батчу
    batch_images = np.vstack(image_list)
    start_time = time.time()
    predictions = Model.predict(batch_images, batch_size=64, verbose=0)
    end_time = time.time()

    for i in range(len(image_list)):
        predicted_label = np.argmax(predictions[i])
        List_IMG_label[i]["Labl"] = Labels[predicted_label]

    #for i in range(len(image_list)):
      #  predicted_label = np.argmax(predictions[i])
      #  index = int(predicted_label)
      #  predictions_list.append(Labels[index] )
        # Поновлення значення по індексу від 
      #  List_IMG_label[i]["Labl"] = Labels[index]


    print(f"Час передбачення: {(end_time - start_time) * 1000:.2f} ms -" + "Name " + SamleName )
    return List_IMG_label


def PredictIMG():
    import time
    import tensorflow as tf
    from tkinter import Tk, filedialog
    import numpy as np
    from PIL import Image
    import os
    import pickle

    from tkinter import Tk, filedialog

    global Labels, Model
    List_IMG_label.clear()
    # Відкрийте вікно Tkinter для вибору файлу зображення
    root = Tk()
    root.withdraw()  # Сховати основне вікно Tkinter
    image_path = filedialog.askopenfilename(title="Виберіть зображення")
    root.destroy()  # Закрийте вікно Tkinter

    if not image_path:
        print("Зображення не вибрано.")
        return

    # Завантаження зображення
    img = Image.open(image_path)
    img = img.resize((100, 100))  # Змініть розмір, якщо потрібно
    img_array = np.array(img) / 255.0  # Нормалізація
    img_array = np.expand_dims(img_array, axis=0)  # Додайте вимір батчу

    # Прогноз для зображення
    start_time = time.time()
    predictions = Model.predict(img_array, verbose=0)
    end_time = time.time()

    predicted_label = np.argmax(predictions[0])
    List_IMG_label.append({"Labl": Labels[predicted_label], "Image": img})

    print(f"Час передбачення: {(end_time - start_time) * 1000:.2f} ms - Name: { Labels[predicted_label]}")
    return List_IMG_label





    
List_IMG_label = []
def Predict1(root_directory,os):

    from tkinter import Tk, filedialog
    import numpy as np
    from PIL import Image
    global  Labels
    global List_IMG_label

   # Отримати останню папку з root_directory
    SamleName = os.path.basename(os.path.normpath(root_directory))

    #import keras.models as load_model
    # Відкрийте вікно Tkinter для вибору файлу зображення
    #root = Tk()
    #root.withdraw()  # Сховати основне вікно Tkinter
    #image_path = filedialog.askopenfilename(title="Виберіть зображення")
    # Закрийте вікно Tkinter
    #root.destroy()

    # Завантажте навчену модель
    # Отримайте шлях без останнього каталогу
    #parent_directory = os.path.dirname(root_directory)

    # Збережений шлях до моделі
    # Створіть шлях до файлу 'saved_model.pb'
    #model_directory = "C:/Users/HP 850 G6/Desktop/WORK/DataSet/models"
    #model_directory = os.path.join(parent_directory, 'models', 'saved_model.pb')
    global Model
    #Model = load_model(model_directory)

    image_list = []
    predictions_list = []
    List_IMG_label.clear();
    for File in  os.listdir(root_directory):

        Img_File = os.path.join(root_directory, File)
 
        # Завантаження моделі
        # Завантаження та підготовка зображення для передачі в модель
        img = Image.open(Img_File )
        img = img.resize((100, 100))  # Змініть розмір до розміру, який використовувався під час навчання моделі
        img_array = np.array(img)  # Перетворення до масиву NumPy
        img_array = np.expand_dims(img_array, axis=0)  # Додавання додаткового розміру для батча
        image_list.append(img_array)
        List_IMG_label.append ({"Labl": "", "Image": img}) 
    #for Img in  image_list:
        # Зробіть прогноз
        #predictions = Model.predict(Img, verbose=0)
    start_time = time.time()   
           # Об'єднайте всі зображення в один батч
    batch_images = np.vstack(image_list)
        # Зробіть прогноз для всього батчу
    predictions = Model.predict(batch_images, batch_size=64)#, batch_size=32, verbose=0

        # Виведіть результат
        #i=0
        #while i < 10000 :
        #i +=1
    for i in range(len(image_list)):
        predicted_label = np.argmax(predictions[i])
        index = int(predicted_label)
        predictions_list.append(Labels[index] )
        # Поновлення значення по індексу від 
        List_IMG_label[i]["Labl"] = Labels[index]
    end_time = time.time()

    print(f"Час передбачення: {(end_time - start_time) * 1000:.2f} ms -" + "Name " + SamleName )
    return List_IMG_label