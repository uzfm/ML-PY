
from colorama import Fore, Style
from colorama import init
init(autoreset=True)  # Автоматичне скидання кольору після кожного виводу


import tensorflow as tf

print(f"{Fore.CYAN}⚙️  Scanning for available GPUs...{Style.RESET_ALL}")

# --- GPU DETECTION ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"{Fore.GREEN}✅ {len(gpus)} GPU(s) detected:{Style.RESET_ALL}")
    for i, gpu in enumerate(gpus):
        try:
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', 'Unknown GPU')
        except:
            name = f"Device {i}"
        print(f"   {Fore.YELLOW}🔋 GPU {i + 1}: {name}{Style.RESET_ALL}")
    
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"{Fore.CYAN}🚀 Active GPU: {Fore.GREEN}{name}{Style.RESET_ALL}")
    except RuntimeError as e:
        print(f"{Fore.RED}❌ Error configuring GPU: {e}{Style.RESET_ALL}")
else:
    print(f"{Fore.YELLOW}⚠️  No GPUs found.{Style.RESET_ALL}")
    print(f"{Fore.CYAN}💡 Active Device: {Fore.BLUE}CPU (Default fallback){Style.RESET_ALL}")



import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from keras.applications import ResNet50
from keras import layers, models, mixed_precision
import keras
import sys
import konvertToOnix


Labels = []  # Зберігаємо мітки

class Config:
    def __init__(self, dictionary):
        # Оголошуємо параметри конфігурації
        self.Device = str(dictionary.get('Device', 'C2S10'))
        self.Epoh = int(dictionary.get('Epochs', 5))
        self.BatchSize = int(dictionary.get('BatchSize', 32))
        self.Colour = str(dictionary.get('Colour', 'RGB'))
        self.ImgDim = int(dictionary.get('ImgDim', 100))
        self.ValidSplit = float(dictionary.get('ValidSplit', '0.1').replace(',', '.'))
        self.ChooseModeMl = str(dictionary.get('ChooseModeMl', 'ResNet50'))


# Функція для читання словника з файлу
def read_dictionary(file_path):
    try:
        dictionary = {}
        with open(file_path, 'r') as file:
            for line in file:
                if ': ' in line:
                    key, value = line.strip().split(': ', 1)
                    dictionary[key] = value
                else:
                    print(f"{Fore.MAGENTA}❌🧾 Incorrect line format in 'Settings.txt': {line.strip()} {Style.RESET_ALL}")
                    
        # Повертаємо словник після успішного читання
        print(f"{Fore.GREEN}✅📝 Successfully read configuration from '{file_path}'.{Style.RESET_ALL}")
        
    except Exception as e:
        print(f"{Fore.RED}🔥🧾 Failed to open the file 'Settings.txt': {e} {Style.RESET_ALL}")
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

                if config.Colour == 'RGB':
                # Перевірте, чи є це зображення
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        # Завантажте та додайте зображення та мітку до списку
                        try:
                            image = Image.open(file_path).convert('RGB')  # Конвертувати до RGB
                            image = image.resize((config.ImgDim, config.ImgDim))  # Змінити розмір
                            images.append(np.array(image))  # Перетворити до NumPy масиву
                            labels.append(label)
                        except Exception as e:
                            print(f"{Fore.RED}🔥 Failed to process image '{file_path}': {e} {Style.RESET_ALL}")
                elif config.Colour == 'Gray':
                    # Для градацій сірого
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        # Завантажте та додайте зображення та мітку до списку
                        try:
                            image = Image.open(file_path).convert('L')  # Конвертувати до градацій сірого
                            image = image.resize((config.ImgDim, config.ImgDim))  # Змінити розмір
                            images.append(np.array(image))  # Перетворити до NumPy масиву
                            labels.append(label)
                        except Exception as e:
                            print(f"{Fore.RED}🔥 Failed to process image '{file_path}': {e} {Style.RESET_ALL}")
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
        # Додати канал для градацій сірого, якщо потрібно
        if len(image.shape) == 2:  # Якщо зображення має лише 2 виміри (height, width)
            image = tf.expand_dims(image, axis=-1)  # Додати канал (height, width, 1)

        image = tf.image.random_flip_left_right(image)  # Дзеркальне відображення
        image = tf.image.resize(image, (config.ImgDim, config.ImgDim))  # Зміна розміру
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
    print(f"{Fore.CYAN}{'='*50}")
    print(f"{Fore.GREEN}{'📊 DATASET INFO 📊':^50}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}")
    # Виведення інформації про тренувальний набір
    print(f"{Fore.YELLOW}{'🧠 [TRAIN SET]':<25}{Fore.MAGENTA}{len(train_images):>10} {'images'}{Style.RESET_ALL}")
    # Виведення інформації про тестовий набір
    print(f"{Fore.YELLOW}{'⚡ [TEST SET]':<25}{Fore.MAGENTA}{len(test_images):>10} {'images'}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}")

    return train_dataset, test_dataset  

def ModelInst1(num_classes, config):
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




def print_colored_summary(model):
    """
    Функція для виведення зведеної інформації про модель з кольоровим форматуванням.
    Виводить шари моделі, їх розміри та кількість параметрів.
    """
    print(f"{Fore.CYAN}{'='*60}")
    print(f"{Fore.GREEN}{'Model Summary':^60}")
    print(f"{Fore.CYAN}{'='*60}")
    
    # Виведення заголовка
    print(f"{Fore.YELLOW}{'Layer (type)':<30}{'Output Shape':<30}{'Param #':<20}")
    print(f"{Fore.CYAN}{'-'*60}")
    
    # Проходимо по кожному шару моделі
    total_params = 0
    for layer in model.layers:
        layer_name = f"{layer.__class__.__name__}"
        output_shape = str(layer.output_shape)
        param_count = layer.count_params()
        total_params += param_count
        
        # Виведення інформації про шар
        print(f"{Fore.MAGENTA}{layer_name:<30}{output_shape:<30}{Fore.RED}{param_count:<20}")
    
    print(f"{Fore.CYAN}{'='*60}")
    print(f"{Fore.GREEN}{'Total Params:':<50}{Fore.YELLOW}{total_params}")
    print(f"{Fore.CYAN}{'='*60}")


def create_res_block(input_tensor, filters, blocks):
    x = input_tensor
    for i in range(blocks):
        y = layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(x)
        y = layers.BatchNormalization()(y)
        
        y = layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(y)
        y = layers.BatchNormalization()(y)
        
        if i == 0 and x.shape[-1] != filters:
            x = layers.Conv2D(filters, (1, 1), padding='same', activation='relu')(x)
        
        x = layers.Add()([x, y])
    return x

def ModelInst( num_classes , config):

    

    # Шар 1
    if config.Colour == 'RGB':
        inputs = keras.Input(shape=(config.ImgDim, config.ImgDim, 3), name="img")
    else:
        inputs = keras.Input(shape=(config.ImgDim, config.ImgDim, 1), name="img")



    x = layers.Rescaling(1.0 / 255)(inputs)
    
    x1 = layers.Conv2D(64, (6, 6), strides=(2, 2), padding='same', activation='relu', use_bias=True)(x)
    x1 = layers.BatchNormalization()(x1)
    
    x2 = layers.Conv2D(64, (2, 2), strides=(2, 2), padding='same', activation='relu', use_bias=True)(x)
    x2 = layers.BatchNormalization()(x2)
    
    concatenated = layers.Concatenate()([x1, x2])
    x = layers.Add()([x1, x2])
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
    
    strides = [64, 128, 128, 128, 256]
    for s in strides:
        x = create_res_block(x, s, 2)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name="ResNet50")
    print_colored_summary(model)
    
    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=1e-7),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )
    return model


#🔎 Пояснення, коли та чому з’являються повідомлення:
# 1.Якщо розмір зображення інший: Image dimension or channel mismatch
# 2.Якщо змінилась кількість класів: Number of output classes changed
# 3.Якщо взагалі не вдалося завантажити модель: Error while loading, fallback to new model
# 4.Завжди підказує: Re-train model to update weights for new structure
# 5.Якщо модель не знайдена: No model file found, creating new model
# 6.Якщо модель успішно завантажена: Model successfully loaded with matching input/output configuration
# 7.Якщо модель не вдалося зберегти: Error saving model to path
# 8.Якщо не вдалося зберегти мітки: Error saving labels to path
# 9.Якщо не вдалося відкрити датасет: Failed to open datasets
# 10.Якщо не вдалося обробити зображення: Failed to process image
# 11.Якщо не вдалося зберегти модель: Save failed

def load_or_create_model(model_directory, ModelInst, num_classes, config, Colour_Model):
        
    #Loads existing model or creates a new one if shape or class mismatch occurs.
    #Transfers weights from the old model where possible.
   

    model_path = os.path.join(model_directory, "model.keras")

    if os.path.exists(model_path):
        try:
            print(f"{Fore.YELLOW}📥 Attempting to load existing model...{Style.RESET_ALL}")
            old_model = tf.keras.models.load_model(model_path)

            input_shape_mismatch = (
                old_model.input_shape[1] != config.ImgDim or
                old_model.input_shape[2] != config.ImgDim or
                old_model.input_shape[3] != Colour_Model
            )

            output_shape_mismatch = (
                old_model.output_shape[-1] != num_classes
            )

            if input_shape_mismatch or output_shape_mismatch:
                print(f"{Fore.RED}⚠️ Model structure mismatch detected.{Style.RESET_ALL}")
                
                if input_shape_mismatch:
                    print(f"{Fore.RED}Input shape mismatch detected.{Style.RESET_ALL}")
                    print(f"{Fore.RED}Expected input shape: (None, {config.ImgDim}, {config.ImgDim}, {Colour_Model}){Style.RESET_ALL}")
                    print(f"{Fore.RED}But loaded model has: {old_model.input_shape}{Style.RESET_ALL}")
                    print(f"{Fore.RED}Reason: The model was trained with different image dimensions or channel count. A new model must be created to match the current configuration.{Style.RESET_ALL}")

                if output_shape_mismatch:
                    print(f"{Fore.RED}Output shape mismatch (number of classes) detected.{Style.RESET_ALL}")
                    print(f"{Fore.RED}Expected output shape: (None, {num_classes}){Style.RESET_ALL}")
                    print(f"{Fore.RED}But loaded model has: {old_model.output_shape}{Style.RESET_ALL}")
                    print(f"{Fore.RED}Reason: The number of output classes has changed. The final classification layer is incompatible and must be recreated.{Style.RESET_ALL}")

                print(f"{Fore.YELLOW}🔁 Creating a new model and attempting to transfer compatible weights...{Style.RESET_ALL}")

                # Створюємо нову модель
                new_model = ModelInst(num_classes, config)

                # Перенесення ваг усіх сумісних шарів, крім останнього
                for old_layer, new_layer in zip(old_model.layers[:-1], new_model.layers[:-1]):
                    try:
                        new_layer.set_weights(old_layer.get_weights())
                    except Exception as e:
                        print(f"{Fore.RED}⚠️ Failed to set weights for layer '{new_layer.name}': {e}{Style.RESET_ALL}")

                print(f"{Fore.GREEN}✅ New model created. All compatible weights transferred (except last layer).{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}📝 Note: You should re-train the model to adjust weights for the new class configuration.{Style.RESET_ALL}")
                return new_model

            else:
                print(f"{Fore.GREEN}✅ Model successfully loaded with matching input/output configuration.{Style.RESET_ALL}")
                return old_model

        except Exception as e:
            print(f"{Fore.RED}❌ Failed to load model: {e}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}🔁 Creating a new model from scratch...{Style.RESET_ALL}")
            return ModelInst(num_classes, config)

    else:
        print(f"{Fore.YELLOW}📦 No model file found. Creating new model...{Style.RESET_ALL}")
        return ModelInst(num_classes, config)





def print_training_progress(epoch, total_epochs, train_loss, train_accuracy, val_loss, val_accuracy):
    """
    Displays compact training progress with metrics in a single line.
    """
    print(
        f"{Fore.YELLOW}Epoch {epoch}/{total_epochs}{Style.RESET_ALL} | "
        f"{Fore.GREEN}Training Metrics: Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2%}{Style.RESET_ALL} | "
        f"{Fore.BLUE}Validation Metrics: Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2%}{Style.RESET_ALL}"
    )

def print_final_summary(total_epochs, final_train_loss, final_train_accuracy, final_val_loss, final_val_accuracy):
    """
    Displays a detailed summary after training completion.
    """
    print(f"\n{Fore.CYAN}{'='*50}")
    print(f"{Fore.GREEN}{'📊 FINAL TRAINING SUMMARY':^50}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}")
    print(f"{Fore.MAGENTA}{'Training Metrics':<25}{Style.RESET_ALL}---  {Fore.GREEN}Loss: {final_train_loss:.4f}{Style.RESET_ALL}   {Fore.GREEN}Accuracy: {final_train_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.MAGENTA}{'Validation Metrics':<25}{Style.RESET_ALL}---  {Fore.BLUE}Loss: {final_val_loss:.4f}{Style.RESET_ALL}  {Fore.BLUE}Accuracy: {final_val_accuracy:.2%}{Style.RESET_ALL}  ---")
  

    
    # Overall model accuracy
    overall_accuracy = (final_train_accuracy + final_val_accuracy) / 2
    print(f"\n{Fore.CYAN}{'Overall Model Accuracy:':<25}{Fore.YELLOW}{overall_accuracy:.2%}{Style.RESET_ALL}")

    # Explanation of metrics
    print(f"\n{Fore.YELLOW}{'📌 Explanation of Metrics':<25}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}Training Loss:{Style.RESET_ALL} Indicates how well the model is learning on the training data.")
    print(f"{Fore.GREEN}Training Accuracy:{Style.RESET_ALL} Percentage of correct predictions on the training data.")
    print(f"{Fore.BLUE}Validation Loss:{Style.RESET_ALL} Indicates how well the model performs on the validation data.")
    print(f"{Fore.BLUE}Validation Accuracy:{Style.RESET_ALL} Percentage of correct predictions on the validation data.")

    # Recommendations
    print(f"\n{Fore.YELLOW}{'📌 Recommendations':<25}{Style.RESET_ALL}")
    if final_val_accuracy > 0.8:
        print(f"{Fore.GREEN}✅ The model demonstrates high accuracy on validation data!{Style.RESET_ALL}")
    elif final_val_accuracy > 0.5:
        print(f"{Fore.YELLOW}⚠️ The model has moderate accuracy. Consider increasing epochs or improving data quality.{Style.RESET_ALL}")
    else:
        print(f"{Fore.RED}❌ Low accuracy. Consider revising the model architecture or improving data quality.{Style.RESET_ALL}")
    
    if final_train_loss > final_val_loss:
        print(f"{Fore.YELLOW}💡 Recommendation: The model might be underfitting. Try increasing the number of epochs.{Style.RESET_ALL}")
    elif final_train_loss < final_val_loss:
        print(f"{Fore.YELLOW}💡 Recommendation: The model might be overfitting. Consider increasing data volume or adding regularization.{Style.RESET_ALL}")
    else:
        print(f"{Fore.GREEN}✅ The balance between training and validation metrics looks good.{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}{Style.RESET_ALL}")

def update_settings_file(file_path, overall_accuracy):
    """
    Оновлює файл Settings.txt, додаючи або оновлюючи значення Overall Model Accuracy.
    """
    try:
        lines = []
        updated = False

        # Читаємо існуючий файл
        with open(file_path, 'r') as file:
            for line in file:
                if line.startswith("Overall Model Accuracy:"):
                    # Оновлюємо рядок, якщо він вже існує
                    lines.append(f"Overall Model Accuracy: {overall_accuracy:.2%}\n")
                    updated = True
                else:
                    lines.append(line)

        # Якщо рядок не знайдено, додаємо його в кінець
        if not updated:
            lines.append(f"Overall Model Accuracy: {overall_accuracy:.2%}\n")

        # Записуємо оновлений файл
        with open(file_path, 'w') as file:
            file.writelines(lines)

        print(f"{Fore.GREEN}✅ Overall Model Accuracy saved to Settings.txt: {overall_accuracy:.2%} {Style.RESET_ALL}")

    except Exception as e:
        print(f"{Fore.RED}❌ Failed to update Settings.txt: {e}{Style.RESET_ALL}")




def Fit(root_directory, config):
    # Увімкнення eager execution
    tf.config.run_functions_eagerly(True)
    # Увімкнення debug mode для tf.data
    tf.data.experimental.enable_debug_mode()
    # Встановлення політики mixed precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)  # Використовуйте set_global_policy (коректніше в TensorFlow 2.18)

    # Підготовка директорій
    model_directory = os.path.join(root_directory)   #"models"
    SAMPLES_directory = os.path.join(root_directory, "SAMPLES")
    os.makedirs(model_directory, exist_ok=True)
    

    # 📦 Path to the saved model.
    # 🖼️ Directory for sample images.
    # 🗂️ Root directory of the project.

    print(f"{Fore.CYAN}📦 Model Path      :  {Fore.BLUE}{model_directory}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}🖼️  Sample Images   : {Fore.BLUE}{SAMPLES_directory}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}🗂️  Root Directory  : {Fore.BLUE}{root_directory}{Style.RESET_ALL}")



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
    
    # Створення моделі

    model =  load_or_create_model(model_directory, ModelInst, num_classes, config, Colour_Model)



    # Навчання моделі
    try:

     # model.fit(train_dataset, epochs=config.Epoh, validation_data=test_dataset)
    
        total_epochs = config.Epoh
        final_train_loss, final_train_accuracy = 0, 0
        final_val_loss, final_val_accuracy = 0, 0

        for epoch in range(1, total_epochs + 1):
            # Навчання на одній епосі
            history = model.fit(
                train_dataset,
                validation_data=test_dataset,
                epochs=1,
                verbose=0  # Вимикаємо стандартний вивід
            )

            # Отримання метрик
            train_loss = history.history['loss'][0]
            train_accuracy = history.history['accuracy'][0]
            val_loss = history.history['val_loss'][0]
            val_accuracy = history.history['val_accuracy'][0]

            # Збереження фінальних метрик
            final_train_loss, final_train_accuracy = train_loss, train_accuracy
            final_val_loss, final_val_accuracy = val_loss, val_accuracy

            # Вивід прогресу
            print_training_progress(epoch, total_epochs, train_loss, train_accuracy, val_loss, val_accuracy)

        # Вивід підсумку після завершення навчання
        print_final_summary(total_epochs, final_train_loss, final_train_accuracy, final_val_loss, final_val_accuracy)

         # Обчислення загальної точності моделі
        overall_accuracy = (final_train_accuracy + final_val_accuracy) / 2

        # Оновлення Settings.txt
        settings_file_path = os.path.join(root_directory, 'Settings.txt')
        update_settings_file(settings_file_path, overall_accuracy)





    except Exception as e:
        raise RuntimeError(f"Помилка під час навчання: {e}")

    # Збереження моделі у форматі TensorFlow SavedModel
    PachModel=os.path.join(model_directory, "model.keras")
    PachModelH5 = os.path.join(model_directory, "model.h5")

        

    try:
        model.save(PachModel)     # Зберігається в форматі .keras
        model.save(PachModelH5)   # Зберігається в форматі .h5

        print(f"{Fore.CYAN}💾 Model saved successfully to:{Style.RESET_ALL}")
        print(f"{Fore.GREEN} ├── {PachModel} (.keras){Style.RESET_ALL}")
        print(f"{Fore.GREEN} └── {PachModelH5} (.h5){Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}❌ ERROR saving model to path: {PachModel}{Style.RESET_ALL}")
        raise RuntimeError(f"{Fore.RED}🔥 Save failed: {e}{Style.RESET_ALL}")

    # Збереження міток
    try:
        data_file_path = os.path.join(model_directory, "Labels.txt")
        with open(data_file_path, 'w') as file:
            for label in Labels:
                file.write(label + '\n')  # Кожен елемент у новому рядку

        print(f"{Fore.CYAN}🧾 Labels file saved to:{Style.RESET_ALL}")
        print(f"{Fore.GREEN} └── {data_file_path}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}❌ ERROR saving labels to: {data_file_path}{Style.RESET_ALL}")
        raise RuntimeError(f"{Fore.RED}🔥 Save Labels failed: {e}{Style.RESET_ALL}")
        

    konvertToOnix.load_and_convert_model(PachModel , config.Device)




###########################  MAIN #######################################################
# Використання іконок:
# Додано іконки для відображення важливих етапів:
# "📂" - для налаштувань,
# "❌" - для помилок,
# "🚪" - для виходу з програми,
# "✨" - для значень словника.

# Футуристичне форматування:
# Виведення назв та значень словника у стилі, який підкреслює кожен параметр,
# додаючи кольорові позначення та відповідні іконки.
# Наприклад, "✨" перед параметрами конфігурації та "🚀" для початку процесу навчання.

# Оновлений процес завершення програми:
# Після перевірки шляху та зчитування конфігураційного файлу,
# додаються повідомлення з кольорами для кожного кроку.

# Система помилок:
# У разі помилки додано спеціальне виведення з іконками для відображення помилок у процесі роботи.
# Основна частина програми
if __name__ == "__main__":

    root_directory = os.path.dirname(os.path.abspath(__file__))
    Start_URL = None

    if len(sys.argv) > 1:
        print(f"{Fore.YELLOW}📂 Settings file found : {sys.argv} {Style.RESET_ALL}")
        Start_URL = sys.argv[1]
    else:
        Start_URL = os.path.join("E:\\Storage\\DataSet\\GrayHD1010Two")  # Замість цього може бути динамічний шлях

    if not Start_URL or not os.path.exists(Start_URL):
        print(f"{Fore.RED}❌ Invalid model path. Exiting program.{Style.RESET_ALL}")
        input(f"{Fore.RED}🚪 Press Enter to exit... {Style.RESET_ALL}")
        sys.exit(1)  # Завершуємо програму

    print(f" \n")
    print(f"{Fore.CYAN}🔍 Start MODEL URL: {Start_URL}{Style.RESET_ALL} \n")

    file_path = os.path.join(Start_URL, 'Settings.txt')
    dictionary = read_dictionary(file_path)

    # Виведення значень словника у футуристичному стилі
    print(f"---  {Fore.MAGENTA}⚙️    Configuration values loaded:  {Style.RESET_ALL}  ---")
    for key, value in dictionary.items():
        print(f"{Fore.GREEN}✨ {key}: {value} {Style.RESET_ALL}")

    # Створення конфігурації
    config = Config(dictionary)

    try:
        print(f"\n")
        print(f"{Fore.CYAN}🚀 Starting the Fit process...{Style.RESET_ALL} \n")
        Fit(Start_URL, config)
        print(f"{Fore.GREEN}✅ Training process completed successfully!{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}🔥 ERROR: {e} {Style.RESET_ALL}")

    input(f"{Fore.RED}🚪 Press Enter to exit... {Style.RESET_ALL}")
