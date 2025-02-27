import tensorflow as tf
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from keras.applications import ResNet50
from keras import layers, models, mixed_precision
import sys
from colorama import init, Fore, Style
import konvertToOnix

# Ініціалізація colorama
init(autoreset=True)

Labels = []  # Зберігаємо мітки

class Config:
    def __init__(self, dictionary):
        self.Device       = str(dictionary.get('Device', 'C2S10'))
        self.Epoh         = int(dictionary.get('Epochs', 5))
        self.BatchSize    = int(dictionary.get('BatchSize', 32))
        self.Colour       = str(dictionary.get('Colour', 'RGB'))
        self.ImgDim       = int(dictionary.get('ImgDim', 100))
        self.ValidSplit   = float(dictionary.get('ValidSplit', '0.1').replace(',', '.'))
        self.ChooseModeMl = str(dictionary.get('ChooseModeMl', 'ResNet50'))

def read_dictionary(file_path):
    try:
        dictionary = {}
        with open(file_path, 'r') as file:
            for line in file:
                if ': ' in line:
                    key, value = line.strip().split(': ', 1)
                    dictionary[key] = value
                else:
                    print(f"{Fore.MAGENTA} Incorrect line format in 'Settings.txt': {line.strip()}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED} Failed to open the file 'Settings.txt': {e} {Style.RESET_ALL}")
    return dictionary

def OpenDatSet(root_directory, config):
    # Створіть порожній список для зберігання зображень та міток
    images = []
    labels = []

    # Пройдіться по всіх піддиректоріях у кореневій директорії
    for subdirectory in os.listdir(root_directory):
        subdirectory_path = os.path.join(root_directory, subdirectory)

        # Перевірте, чи є це директорія
        if os.path.isdir(subdirectory_path):
            # Встановіть мітку для кожної піддиректорії (використовуйте назву папки)
            label = subdirectory
            Labels.append(label)

            # Пройдіться по всіх файлів у піддиректорії
            for file in os.listdir(subdirectory_path):
                file_path = os.path.join(subdirectory_path, file)

                # Перевірте, чи є це зображення
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    # Завантажте та додайте зображення та мітку до списку
                    image = Image.open(file_path).convert('RGB')  # Конвертувати до RGB
                    image = image.resize((config.ImgDim, config.ImgDim))  # Змінити розмір
                    images.append(np.array(image))  # Перетворити до NumPy масиву
                    labels.append(label)

    # Конвертація зображень до тензорів
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    images = images / 255.0  # Нормалізація пікселів

    # Перетворення міток
    label_encoder = OrdinalEncoder()
    labels_encoded = label_encoder.fit_transform(np.array(labels).reshape(-1, 1)).flatten()

    # Поділ даних на тренувальні та тестові набори (працюємо з NumPy масивами)
    images = np.array(images)  # Перевести зображення в NumPy масив
    labels_encoded = np.array(labels_encoded)  # Перевести мітки в NumPy масив

    train_images, test_images, train_labels, test_labels = train_test_split(
        images, labels_encoded, test_size=config.ValidSplit, random_state=42)

    # Створення TensorFlow Dataset
    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels))

    # Аугментація зображень
    def augment(image, label):
        image = tf.image.random_flip_left_right(image)  # Дзеркальне відображення
        image = tf.image.random_brightness(image, max_delta=0.2)  # Зміна яскравості
        image = tf.image.resize(image, (config.ImgDim, config.ImgDim))  # Зміна розміру до оригінального
        return image, label

    # Перемішування, аугментація та батчинг
    train_dataset = (
        train_dataset
        .shuffle(buffer_size=len(train_images))
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size=config.BatchSize)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_dataset = (
        test_dataset
        .batch(batch_size=config.BatchSize)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Виведення розмірів наборів даних
    print(f"{Fore.MAGENTA} Training set size: {len(train_images)}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA} Test set size: {len(test_images)} {Style.RESET_ALL}")
    return train_dataset, test_dataset

def ModelInst(num_classes, config):
    model = models.Sequential()

    # Шар 1
    if config.Colour == 'RGB':
        model.add(layers.Conv2D(16, (3, 3), activation='relu', input_shape=(config.ImgDim, config.ImgDim, 3), strides=2, padding='same'))
    else:
        model.add(layers.Conv2D(16, (3, 3), activation='relu', input_shape=(config.ImgDim, config.ImgDim, 1), strides=2, padding='same'))
    

    model.add(layers.BatchNormalization())

    # Шар 2
    model.add(layers.Conv2D(32, (3, 3), activation='relu', strides=2, padding='same'))
    model.add(layers.BatchNormalization())

    # Шар 3
    model.add(layers.Conv2D(64, (3, 3), activation='relu', strides=2, padding='same'))
    model.add(layers.BatchNormalization())

    # Шар 4 (новий, покращення точності)
    model.add(layers.Conv2D(128, (3, 3), activation='relu', strides=2, padding='same'))
    model.add(layers.BatchNormalization())

    # Глобальне усереднення (замість Flatten)
    model.add(layers.GlobalAveragePooling2D())

    # Повнозв'язний шар
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dropout(0.4))

    # Вихідний шар
    model.add(layers.Dense(num_classes, activation='softmax'))

    # Оптимізатор AdamW + Cosine Decay
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.001, decay_steps=10000, alpha=0.1
    )
    optimizer = 'adam'
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    # Компіляція
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    return model


def Fit(root_directory, config):
    # Увімкнення eager execution
    tf.config.run_functions_eagerly(True)
    # Встановлення політики mixed precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)  # Використовуйте set_global_policy (коректніше в TensorFlow 2.18)

    # Підготовка директорій
    model_directory = os.path.join(root_directory)   #"models"
    SAMPLES_directory = os.path.join(root_directory, "SAMPLES")
    os.makedirs(model_directory, exist_ok=True)
    
    print(f"{Fore.BLUE} Pash Model-  {model_directory}{Style.RESET_ALL}") 
    print(f"{Fore.BLUE} Pash Samples Img-  {SAMPLES_directory}{Style.RESET_ALL}") 
    print(f"{Fore.BLUE} Pash Sampl-  {root_directory}{Style.RESET_ALL}")   

    # Завантаження даних
    try:
        train_dataset, test_dataset = OpenDatSet(SAMPLES_directory,config)
    except Exception as e:
        raise RuntimeError(f"{Fore.RED} Failed to open datasets: {e}.{Style.RESET_ALL}")
       


    # Оптимізація датасетів
    train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
    test_dataset = test_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    # Визначення кількості класів
    num_classes = len(set(Labels))


    Colour_Model=3
    if(config.Colour != 'RGB'):
        Colour_Model=1
    
    # Спроба завантажити модель
    try:
        model = tf.keras.models.load_model(os.path.join(model_directory, "model.keras"))
        print(f"{Fore.GREEN} Model successfully loaded.{Style.RESET_ALL}")

        if( model.input_shape[1] != config.ImgDim) | (model.input_shape[3] != Colour_Model  ) :  # Перевірка розміру зображення
            print(f"{Fore.RED} Failed to load model: Model parameters incorrect. Will be creating new model.{Style.RESET_ALL}")
            print(f"{Fore.RED} Load model shape: {model.input_shape}.{Style.RESET_ALL}")
            print(f"{Fore.RED} Input shape: (Nome, {config.ImgDim}, {config.ImgDim}, {Colour_Model}).{Style.RESET_ALL}")

            model = ModelInst(num_classes,config)  # Переконайтесь, що ModelInst правильно визначено

            print(f"{Fore.GREEN} Model successfully lcreated.{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED} Failed to load model: {e}. Creating a new model.{Style.RESET_ALL}")
        model = ModelInst(num_classes,config)  # Переконайтесь, що ModelInst правильно визначено

    # Навчання моделі
    try:
        model.fit(train_dataset, epochs=config.Epoh, validation_data=test_dataset)
    except Exception as e:
        raise RuntimeError(f"Помилка під час навчання: {e}")

    # Збереження моделі у форматі TensorFlow SavedModel
    try:
        model.save(os.path.join(model_directory, "model.keras"))  # Зберігається в форматі keras
        print(f"{Fore.GREEN} Model Saved  {model_directory}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED} ERROR Model Saved  {model_directory}{Style.RESET_ALL}")
        raise RuntimeError(f"{Fore.RED} ERROR: {e}{Style.RESET_ALL}")

    # Збереження додаткових даних
    try:
        data_file_path = os.path.join(model_directory, "Labels.txt")
        with open(data_file_path, 'w') as file:
            for label in Labels:
                file.write(label + '\n')  # кожен елемент у новому рядку
        print(f"{Fore.GREEN} Saved Labels to {data_file_path}{Style.RESET_ALL}")
    except Exception as e:
        raise RuntimeError(f"ERROR Save Labels: {e}")
    
    konvertToOnix.load_and_convert_model(os.path.join(model_directory, "model.keras") , config.Device)


if __name__ == "__main__":



    root_directory = os.path.dirname(os.path.abspath(__file__))
    

    if len(sys.argv) > 1:
        print(f"{Fore.YELLOW} Settings file found : {sys.argv} {Style.RESET_ALL}")
        root_directory = sys.argv[1]

    if not os.path.exists(root_directory):
        print(f"{Fore.RED} Settings file not found: {root_directory}{Style.RESET_ALL}")
        input(f"{Fore.RED} Press Enter to exit... {Style.RESET_ALL}")
        sys.exit(1)  

    file_path = os.path.join(root_directory, 'Settings.txt')
    Start_URL = read_dictionary(file_path).get('URL_Folder_Model', None)

    if not Start_URL or not os.path.exists(Start_URL):
        print(f"{Fore.RED} Invalid model path. Exiting program.{Style.RESET_ALL}")
        input(f"{Fore.RED} Press Enter to exit... {Style.RESET_ALL}")
        exit(1)

    print(f"{Fore.BLUE} Start URL: {Start_URL }{Style.RESET_ALL}")   
    file_path = os.path.join(Start_URL , 'Settings.txt')
    dictionary = read_dictionary(file_path)

    # Виведення значень словника у стовпчик
    for key, value in dictionary.items():
        print(f"{Fore.GREEN} {key}: {value}{Style.RESET_ALL}")

    # Створення конфігурації
    config = Config(dictionary)

    try:
        Fit(Start_URL, config)
    except Exception as e:
        print(f"{Fore.RED} ERROR: {e} {Style.RESET_ALL}")

    input(f"{Fore.RED} Press Enter to exit... {Style.RESET_ALL}")
