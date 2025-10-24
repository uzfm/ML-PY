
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
import metric_learning
from metric_learning import MetricLearningConfig, MetricLearningModel, MetricLearningEvaluator
from efficient_data_loader import create_efficient_datasets, EfficientDataGenerator


Labels = []  # Зберігаємо мітки

class Config:
    def __init__(self, dictionary):
        # Оголошуємо параметри конфігурації з безпечним парсингом
        self.Device = str(dictionary.get('Device', 'C2S10'))
        self.Epoh = self._safe_int(dictionary.get('Epochs', '5'))
        self.BatchSize = self._safe_int(dictionary.get('BatchSize', '32'))
        self.Colour = str(dictionary.get('Colour', 'RGB'))
        self.ImgDim = self._safe_int(dictionary.get('ImgDim', '100'))
        self.ValidSplit = self._safe_float(dictionary.get('ValidSplit', '0.1'))
        self.ChooseModeMl = str(dictionary.get('ChooseModeMl', 'ResNet50'))
        
        # Додаємо параметри для Metric Learning з безпечним парсингом
        self.UseMetricLearning = self._safe_bool(dictionary.get('UseMetricLearning', 'False'))
        self.MetricLearningType = str(dictionary.get('MetricLearningType', 'triplet'))  # triplet, center_loss
        self.EmbeddingDim = self._safe_int(dictionary.get('EmbeddingDim', '128'))
        self.TripletMargin = self._safe_float(dictionary.get('TripletMargin', '0.5'))
        self.CenterLossAlpha = self._safe_float(dictionary.get('CenterLossAlpha', '0.5'))
        self.CenterLossFactor = self._safe_float(dictionary.get('CenterLossFactor', '0.003'))
        
        # Нові параметри для контролю регуляризації та навчання
        self.DropoutRate1 = self._safe_float(dictionary.get('DropoutRate1', '0.4'))      # Dropout для conv шарів
        self.DropoutRate2 = self._safe_float(dictionary.get('DropoutRate2', '0.6'))      # Dropout для dense шарів
        self.DropoutRate3 = self._safe_float(dictionary.get('DropoutRate3', '0.7'))      # Dropout для фінального шару
        self.L2Regularization = self._safe_float(dictionary.get('L2Regularization', '0.01'))  # L2 регуляризація
        self.LearningRate = self._safe_float(dictionary.get('LearningRate', '0.0005'))   # Learning rate
        self.WeightDecay = self._safe_float(dictionary.get('WeightDecay', '0.01'))       # Weight decay
        
        # Параметри для EarlyStopping та моніторингу
        self.EarlyStoppingPatience = self._safe_int(dictionary.get('EarlyStoppingPatience', '10'))
        self.ReduceLRPatience = self._safe_int(dictionary.get('ReduceLRPatience', '5'))
        self.ReduceLRFactor = self._safe_float(dictionary.get('ReduceLRFactor', '0.5'))
        self.MonitorMetric = str(dictionary.get('MonitorMetric', 'val_loss'))           # val_loss, val_accuracy
        
        # Додаткові параметри навчання
        self.MaxEpochs = self._safe_int(dictionary.get('MaxEpochs', '100'))              # Максимальна кількість епох
        self.SaveBestOnly = self._safe_bool(dictionary.get('SaveBestOnly', 'True'))     # Зберігати тільки найкращу модель
        self.RestoreBestWeights = self._safe_bool(dictionary.get('RestoreBestWeights', 'True'))  # Відновлювати найкращі ваги
        
        # Параметри для великих датасетів
        self.UseEfficientLoader = self._safe_bool(dictionary.get('UseEfficientLoader', 'True'))  # Ефективне завантаження для великих датасетів
        self.MaxBatchSize = self._safe_int(dictionary.get('MaxBatchSize', '64'))         # Максимальний batch size для великих датасетів
        self.MaxImagesPerClass = self._safe_int(dictionary.get('MaxImagesPerClass', '0'))  # Обмеження зображень на клас (0 = без обмежень)
        
        # Пороги спрацьювання ефективного завантаження (налаштовується під комп'ютер)
        self.EfficientLoaderMinTotal = self._safe_int(dictionary.get('EfficientLoaderMinTotal', '10000'))     # Мінімальна кількість загальних зображень
        self.EfficientLoaderMinClass = self._safe_int(dictionary.get('EfficientLoaderMinClass', '1000'))      # Мінімальна кількість зображень на клас
        self.AutoBatchSizeThreshold = self._safe_int(dictionary.get('AutoBatchSizeThreshold', '15000'))       # Поріг автозбільшення batch size

    def _safe_int(self, value, default=0):
        """Безпечне перетворення в int"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0] if value else str(default)
            return int(clean_value)
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Не вдалося перетворити '{value}' в int, використовую {default}{Style.RESET_ALL}")
            return default

    def _safe_float(self, value, default=0.0):
        """Безпечне перетворення в float"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0].replace(',', '.') if value else str(default)
            return float(clean_value)
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Не вдалося перетворити '{value}' в float, використовую {default}{Style.RESET_ALL}")
            return default

    def _safe_bool(self, value, default=False):
        """Безпечне перетворення в bool"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0].lower() if value else str(default).lower()
            return clean_value in ['true', '1', 'yes', 'on']
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Не вдалося перетворити '{value}' в bool, використовую {default}{Style.RESET_ALL}")
            return default


# Функція для читання словника з файлу
def read_dictionary(file_path):
    try:
        dictionary = {}
        with open(file_path, 'r') as file:
            content = file.read()
            
            # Розділяємо по можливих ключах для виправлення злиплих рядків
            import re
            # Знаходимо всі можливі пари ключ:значення
            pattern = r'([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^:]*?)(?=\s*[A-Za-z_][A-Za-z0-9_]*\s*:|$)'
            matches = re.findall(pattern, content, re.DOTALL)
            
            for key, value in matches:
                # Очищуємо ключ та значення від зайвих символів
                key = key.strip()
                value = value.strip().rstrip('\n').rstrip()
                
                # Видаляємо можливі повтори та некоректні символи
                if value and key:
                    dictionary[key] = value
                    
        # Альтернативний метод - читання по рядках (fallback)
        if not dictionary:
            with open(file_path, 'r') as file:
                for line in file:
                    line = line.strip()
                    if ': ' in line and not line.startswith('#'):
                        try:
                            key, value = line.split(': ', 1)
                            dictionary[key.strip()] = value.strip()
                        except ValueError:
                            print(f"{Fore.YELLOW}⚠️ Пропускаємо некоректний рядок: {line}{Style.RESET_ALL}")
                    
        # Повертаємо словник після успішного читання
        print(f"{Fore.GREEN}✅📝 Successfully read configuration from '{file_path}'.{Style.RESET_ALL}")
        print(f"{Fore.CYAN}📋 Знайдено {len(dictionary)} параметрів конфігурації{Style.RESET_ALL}")
        
    except Exception as e:
        print(f"{Fore.RED}🔥🧾 Failed to open the file 'Settings.txt': {e} {Style.RESET_ALL}")
    return dictionary


def estimate_dataset_size(root_directory, max_images_per_class=None):
    """Оцінює розмір датасету для вибору стратегії завантаження"""
    total_images = 0
    max_class_size = 0
    
    for subdirectory in os.listdir(root_directory):
        subdirectory_path = os.path.join(root_directory, subdirectory)
        if os.path.isdir(subdirectory_path):
            all_files = [f for f in os.listdir(subdirectory_path) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            
            if max_images_per_class:
                class_size = min(len(all_files), max_images_per_class)
                print(f"   📋 {subdirectory}: {len(all_files)} -> обмежено до {class_size}")
            else:
                class_size = len(all_files)
                print(f"   📋 {subdirectory}: {class_size}")
            
            total_images += class_size
            max_class_size = max(max_class_size, class_size)
    
    return total_images, max_class_size


def create_datasets_smart(root_directory, config):
    """
    Розумний вибір між звичайним та ефективним завантаженням даних
    """
    # Оцінюємо розмір датасету з можливим обмеженням
    max_per_class = config.MaxImagesPerClass if config.MaxImagesPerClass > 0 else None
    total_images, max_class_size = estimate_dataset_size(root_directory, max_per_class)
    
    print(f"{Fore.CYAN}📊 Аналіз датасету:{Style.RESET_ALL}")
    print(f"   📈 Загальна кількість зображень: {total_images}")
    print(f"   📋 Найбільший клас: {max_class_size} зображень")
    
    if max_per_class:
        print(f"{Fore.YELLOW}⚠️  Обмеження: максимум {max_per_class} зображень на клас{Style.RESET_ALL}")
    
    # Вирішуємо, який метод використовувати (використовуємо конфігуровані пороги)
    use_efficient = (
        config.UseEfficientLoader and 
        (total_images > config.EfficientLoaderMinTotal or max_class_size > config.EfficientLoaderMinClass)
    )
    
    print(f"{Fore.CYAN}🔧 Пороги ефективного завантаження:{Style.RESET_ALL}")
    print(f"   📊 Загальні зображення: >{config.EfficientLoaderMinTotal}")
    print(f"   📋 Зображення на клас: >{config.EfficientLoaderMinClass}")
    print(f"   📦 Автозбільшення batch: >{config.AutoBatchSizeThreshold}")
    
    if use_efficient:
        print(f"{Fore.GREEN}🚀 Використовуємо ЕФЕКТИВНЕ завантаження (великий датасет){Style.RESET_ALL}")
        
        # Автоматично збільшуємо BatchSize для великих датасетів (конфігурований поріг)
        if total_images > config.AutoBatchSizeThreshold:
            config.BatchSize = min(config.MaxBatchSize, max(config.BatchSize, 64))
            print(f"{Fore.YELLOW}⚡ Збільшено BatchSize до {config.BatchSize} для пришвидшення{Style.RESET_ALL}")
        
        return create_efficient_datasets(root_directory, config)
    else:
        print(f"{Fore.BLUE}📁 Використовуємо ЗВИЧАЙНЕ завантаження (малий датасет){Style.RESET_ALL}")
        return create_datasets_legacy(root_directory, config)


def create_datasets_legacy(root_directory, config):
    """
    Звичайне завантаження даних (старий метод)
    """
    return OpenDatSet(root_directory, config)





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
            
            # Лічильник для обмеження зображень на клас
            class_count = 0
            max_per_class = config.MaxImagesPerClass if config.MaxImagesPerClass > 0 else float('inf')

            # Пройдіться по всіх файлів у піддиректорії
            for file in os.listdir(subdirectory_path):
                # Перевіряємо обмеження на кількість зображень на клас
                if class_count >= max_per_class:
                    break
                    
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
                            class_count += 1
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
                            class_count += 1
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

    # Використовуємо стратифікований розподіл, щоб зберегти пропорції класів у train/val
    try:
        train_images, test_images, train_labels, test_labels = train_test_split(
            images, labels_encoded, test_size=config.ValidSplit, random_state=42, stratify=labels_encoded)
    except Exception:
        # Якщо стратифікація не вдається (малий розмір класу),fallback до простого розподілу
        train_images, test_images, train_labels, test_labels = train_test_split(
            images, labels_encoded, test_size=config.ValidSplit, random_state=42)

    # Створення TensorFlow Dataset
    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels))

    # Потужна аугментація зображень для боротьби з overfitting
    def augment(image, label):
        # Додати канал для градацій сірого, якщо потрібно
        if len(image.shape) == 2:  # Якщо зображення має лише 2 виміри (height, width)
            image = tf.expand_dims(image, axis=-1)  # Додати канал (height, width, 1)

        # Сильна аугментація для зменшення overfitting
        image = tf.image.random_flip_left_right(image)  # Дзеркальне відображення
        image = tf.image.random_flip_up_down(image)  # Вертикальне відображення
        
        # Випадкова зміна яскравості
        image = tf.image.random_brightness(image, max_delta=0.3)
        
        # Випадковий контраст
        image = tf.image.random_contrast(image, lower=0.7, upper=1.3)
        
        # Випадкова зміна насиченості та відтінку (тільки для RGB)
        if image.shape[-1] == 3:
            image = tf.image.random_saturation(image, lower=0.7, upper=1.3)
            image = tf.image.random_hue(image, max_delta=0.1)
        
        # Випадкове масштабування (zoom)
        scale = tf.random.uniform([], 0.8, 1.2)
        new_size = tf.cast(tf.cast([config.ImgDim, config.ImgDim], tf.float32) * scale, tf.int32)
        image = tf.image.resize(image, new_size)
        
        # Випадкове обрізання до оригінального розміру
        if scale > 1.0:  # Якщо збільшили, то обрізаємо
            image = tf.image.random_crop(image, size=[config.ImgDim, config.ImgDim, image.shape[-1]])
        else:  # Якщо зменшили, то додаємо padding
            padding_h = config.ImgDim - tf.shape(image)[0]
            padding_w = config.ImgDim - tf.shape(image)[1]
            paddings = [[padding_h//2, padding_h - padding_h//2], 
                       [padding_w//2, padding_w - padding_w//2], 
                       [0, 0]]
            image = tf.pad(image, paddings, 'REFLECT')
        
        # Повернення до точного розміру
        image = tf.image.resize(image, (config.ImgDim, config.ImgDim))
        
        # Обмеження значень пікселів
        image = tf.clip_by_value(image, 0.0, 1.0)
        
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
    
    return train_dataset, test_dataset

def print_dataset_info(result, config):
    """Виводить інформацію про датасет"""
    print(f"{Fore.CYAN}{'='*50}")
    print(f"{Fore.GREEN}{'📊 DATASET INFO 📊':^50}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}")
    
    if len(result) == 4:  # Ефективне завантаження
        train_dataset, val_dataset, num_classes, class_names = result
        
        # Підрахунок кроків для визначення приблизного розміру
        train_steps = len(list(train_dataset.take(1).as_numpy_iterator()))
        val_steps = len(list(val_dataset.take(1).as_numpy_iterator()))
        
        approx_train_size = train_steps * config.BatchSize
        approx_val_size = val_steps * config.BatchSize
        
        print(f"{Fore.YELLOW}{'🧠 [TRAIN SET]':<25}{Fore.MAGENTA}{approx_train_size:>10} {'images (approx)'}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'⚡ [TEST SET]':<25}{Fore.MAGENTA}{approx_val_size:>10} {'images (approx)'}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'📋 [CLASSES]':<25}{Fore.MAGENTA}{num_classes:>10} {'classes'}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'📦 [BATCH SIZE]':<25}{Fore.MAGENTA}{config.BatchSize:>10} {'images/batch'}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'🎨 [AUGMENTATION]':<25}{Fore.GREEN}АВТОМАТИЧНА (flip, brightness, contrast, rotation, zoom){Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'⚡ [LOADING]':<25}{Fore.GREEN}ЕФЕКТИВНЕ (пакетне завантаження){Style.RESET_ALL}")
        
    else:  # Звичайне завантаження  
        train_dataset, test_dataset = result
        
        # Для звичайного завантаження використовуємо старий спосіб
        # Тут потрібно буде додати логіку підрахунку, якщо це необхідно
        print(f"{Fore.YELLOW}{'🧠 [TRAIN SET]':<25}{Fore.MAGENTA}{'(calculating...)'}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'⚡ [TEST SET]':<25}{Fore.MAGENTA}{'(calculating...)'}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'🎨 [AUGMENTATION]':<25}{Fore.GREEN}ПОТУЖНА (flip, brightness, contrast, saturation, zoom){Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'⚡ [LOADING]':<25}{Fore.BLUE}ЗВИЧАЙНЕ (в пам'ять){Style.RESET_ALL}")
    
    print(f"{Fore.CYAN}{'='*50}")  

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

    # Повнозв'язні шари з сильною регуляризацією
    model.add(layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    model.add(layers.Dropout(0.7))  # Сильний dropout
    
    model.add(layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    model.add(layers.Dropout(0.5))

    # Вихідний шар
    model.add(layers.Dense(num_classes, activation='softmax'))

    # Оптимізатор AdamW + Cosine Decay
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0005, decay_steps=10000, alpha=0.1  # Зменшуємо learning rate
    )
    # Використовуємо Adam з weight decay замість AdamW для сумісності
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
                print_model_info(new_model, "Модель з перенесеними вагами")
                return new_model

            else:
                print(f"{Fore.GREEN}✅ Model successfully loaded with matching input/output configuration.{Style.RESET_ALL}")
                return old_model

        except Exception as e:
            print(f"{Fore.RED}❌ Failed to load model: {e}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}🔁 Creating a new model from scratch...{Style.RESET_ALL}")
            new_model = ModelInst(num_classes, config)
            print_model_info(new_model, "Нова модель створена з нуля")
            return new_model

    else:
        print(f"{Fore.YELLOW}📦 No model file found. Creating new model...{Style.RESET_ALL}")
        new_model = ModelInst(num_classes, config)
        print_model_info(new_model, "Нова модель створена")
        return new_model


def print_model_info(model, title):
    """Виводить детальну інформацію про модель"""
    print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}📋 {title.upper()}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    
    print(f"{Fore.YELLOW}🏗️  Архітектура моделі:{Style.RESET_ALL}")
    print(f"   📥 Input:  {model.input_shape}")
    print(f"   📤 Output: {model.output_shape}")
    print(f"   ⚙️  Параметри: {model.count_params():,}")
    print(f"   🏷️  Кількість класів: {model.output_shape[-1]}")
    
    print(f"\n{Fore.YELLOW}🧠 Конфігурація:{Style.RESET_ALL}")
    print(f"   🎯 Optimizer: {model.optimizer.__class__.__name__}")
    print(f"   📏 Loss: {model.loss}")
    print(f"   📊 Metrics: {[m.name for m in model.metrics]}")
    
    print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")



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
    print(f"\n{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}🎯 ПІДСУМОК НАВЧАННЯ ПІСЛЯ {total_epochs} ЕПОХ{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}{'Training Metrics':<25}{Style.RESET_ALL}---  {Fore.GREEN}Loss: {final_train_loss:.4f}{Style.RESET_ALL}   {Fore.GREEN}Accuracy: {final_train_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.MAGENTA}{'Validation Metrics':<25}{Style.RESET_ALL}---  {Fore.BLUE}Loss: {final_val_loss:.4f}{Style.RESET_ALL}   {Fore.BLUE}Accuracy: {final_val_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")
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
    Безпечно оновлює файл Settings.txt, додаючи або оновлюючи значення Overall Model Accuracy.
    """
    try:
        lines = []
        updated = False

        # Читаємо існуючий файл
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                # Перевіряємо, чи це рядок з точністю моделі
                if line.startswith("Overall Model Accuracy:"):
                    # Оновлюємо рядок, якщо він вже існує
                    lines.append(f"Overall Model Accuracy: {overall_accuracy:.2%}\n")
                    updated = True
                elif line:  # Додаємо лише не пусті рядки
                    lines.append(line + "\n")

        # Якщо рядок не знайдено, додаємо його в кінець з порожнім рядком перед ним
        if not updated:
            lines.append("\n")  # Додаємо порожній рядок для відокремлення
            lines.append(f"Overall Model Accuracy: {overall_accuracy:.2%}\n")

        # Записуємо оновлений файл з UTF-8 кодуванням
        with open(file_path, 'w', encoding='utf-8') as file:
            file.writelines(lines)

        print(f"{Fore.GREEN}✅ Overall Model Accuracy safely saved to Settings.txt: {overall_accuracy:.2%} {Style.RESET_ALL}")

    except Exception as e:
        print(f"{Fore.RED}❌ Failed to update Settings.txt: {e}{Style.RESET_ALL}")
        # Створюємо резервну копію налаштувань
        try:
            backup_content = f"""Device: C2S10
Epochs: 50
BatchSize: 32
Colour: RGB
ImgDim: 128
ValidSplit: 0.2
ChooseModeMl: ResNet64
UseMetricLearning: true
MetricLearningType: triplet
EmbeddingDim: 128
TripletMargin: 2.0
CenterLossAlpha: 0.3
CenterLossFactor: 0.001

# Параметри регуляризації
DropoutRate1: 0.4
DropoutRate2: 0.6  
DropoutRate3: 0.7
L2Regularization: 0.01
LearningRate: 0.0005
WeightDecay: 0.01

# Параметри контролю навчання
EarlyStoppingPatience: 10
ReduceLRPatience: 5
ReduceLRFactor: 0.5
MonitorMetric: val_loss
MaxEpochs: 100
SaveBestOnly: true
RestoreBestWeights: true

Overall Model Accuracy: {overall_accuracy:.2%}
"""
            with open(file_path, 'w', encoding='utf-8') as file:
                file.write(backup_content)
            print(f"{Fore.YELLOW}⚠️  Created backup Settings.txt with accuracy: {overall_accuracy:.2%}{Style.RESET_ALL}")
        except:
            print(f"{Fore.RED}❌ Failed to create backup Settings.txt{Style.RESET_ALL}")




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



    # Завантаження даних з розумним вибором методу
    try:
        result = create_datasets_smart(SAMPLES_directory, config)
        
        # Обробляємо результат залежно від типу завантаження
        if len(result) == 4:
            # Ефективне завантаження: train_dataset, val_dataset, num_classes, class_names
            train_dataset, test_dataset, num_classes, class_names = result
            
            # Оновлюємо глобальний список Labels
            global Labels
            Labels = class_names
            
            print(f"{Fore.GREEN}✅ Ефективне завантаження завершено:{Style.RESET_ALL}")
            print(f"   🧠 Train batches: {len(list(train_dataset))}")
            print(f"   ⚡ Val batches: {len(list(test_dataset))}")
            
        else:
            # Звичайне завантаження: train_dataset, test_dataset
            train_dataset, test_dataset = result
            num_classes = len(set(Labels))
            
    except Exception as e:
        raise RuntimeError(f"{Fore.RED} Failed to open datasets: {e}.{Style.RESET_ALL}")
       

    # Оптимізація датасетів тільки для звичайного завантаження
    if len(result) == 2:  # Звичайне завантаження
        train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
        test_dataset = test_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        num_classes = len(set(Labels))
    # Для ефективного завантаження оптимізація вже включена в генератор

    # Виведення інформації про датасет
    print_dataset_info(result, config)

    Colour_Model=3
    if(config.Colour != 'RGB'):
        Colour_Model=1
    
    # Створення моделі
    if config.UseMetricLearning:
        print(f"{Fore.CYAN}🎯 Використовуємо Metric Learning ({config.MetricLearningType})...{Style.RESET_ALL}")
        
        # Спочатку перевіряємо, чи існує збережена модель
        model_path = os.path.join(model_directory, "model.keras")
        embedding_model_path = os.path.join(model_directory, "embedding_model.keras")
        
        if os.path.exists(model_path) and os.path.exists(embedding_model_path):
            try:
                print(f"{Fore.YELLOW}📥 Завантаження існуючої Metric Learning моделі...{Style.RESET_ALL}")
                model = tf.keras.models.load_model(model_path)
                embedding_model = tf.keras.models.load_model(embedding_model_path)
                
                # Перевіряємо сумісність архітектури
                expected_input_shape = (None, config.ImgDim, config.ImgDim, Colour_Model)
                expected_output_shape = (None, num_classes)
                expected_embedding_shape = (None, config.EmbeddingDim)
                
                input_compatible = model.input_shape == expected_input_shape
                output_compatible = model.output_shape == expected_output_shape  
                embedding_compatible = embedding_model.output_shape == expected_embedding_shape
                
                if input_compatible and output_compatible and embedding_compatible:
                    print(f"{Fore.GREEN}✅ Metric Learning модель успішно завантажена!{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}  📊 Класифікаційна модель: {model.input_shape} -> {model.output_shape}{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}  🧠 Embedding модель: {embedding_model.input_shape} -> {embedding_model.output_shape}{Style.RESET_ALL}")
                    
                    # Повторно компілюємо модель з поточними параметрами
                    model.compile(
                        optimizer=keras.optimizers.Adam(learning_rate=config.LearningRate),
                        loss='sparse_categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    
                else:
                    print(f"{Fore.YELLOW}⚠️  Архітектура моделі не сумісна, створюємо нову...{Style.RESET_ALL}")
                    if not input_compatible:
                        print(f"{Fore.RED}  Input shape: очікується {expected_input_shape}, знайдено {model.input_shape}{Style.RESET_ALL}")
                    if not output_compatible:
                        print(f"{Fore.RED}  Output shape: очікується {expected_output_shape}, знайдено {model.output_shape}{Style.RESET_ALL}")
                    if not embedding_compatible:
                        print(f"{Fore.RED}  Embedding shape: очікується {expected_embedding_shape}, знайдено {embedding_model.output_shape}{Style.RESET_ALL}")
                    raise ValueError("Архітектура не сумісна")
                    
            except Exception as e:
                print(f"{Fore.YELLOW}⚠️  Не вдалося завантажити існуючу модель: {e}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}🏗️  Створюємо нову Metric Learning модель...{Style.RESET_ALL}")
                model = None
                embedding_model = None
        else:
            print(f"{Fore.CYAN}🏗️  Створення нової Metric Learning архітектури...{Style.RESET_ALL}")
            model = None
            embedding_model = None
        
        # Якщо модель не завантажилась, створюємо нову
        if model is None or embedding_model is None:
            # Підготовляємо дані для Metric Learning
            print(f"{Fore.CYAN}📊 Підготовка даних для Metric Learning...{Style.RESET_ALL}")
            
            # Отримуємо зображення та мітки з датасету
            all_images = []
            all_labels = []
            
            # Конвертуємо tf.data.Dataset в numpy масиви
            print(f"{Fore.YELLOW}🔄 Конвертація датасету...{Style.RESET_ALL}")
            for batch_images, batch_labels in train_dataset.unbatch().batch(500):  # Великі батчі для швидкості
                all_images.append(batch_images.numpy())
                all_labels.append(batch_labels.numpy())
            
            images_array = np.concatenate(all_images, axis=0)
            labels_array = np.concatenate(all_labels, axis=0)
            
            print(f"{Fore.GREEN}✅ Дані підготовлені: {images_array.shape}, класів: {len(np.unique(labels_array))}{Style.RESET_ALL}")
            
            # Конфігурація для Metric Learning
            ml_config = MetricLearningConfig({
                'EmbeddingDim': str(config.EmbeddingDim),
                'Margin': str(config.TripletMargin),
                'CenterLossAlpha': str(config.CenterLossAlpha),
                'CenterLossFactor': str(config.CenterLossFactor),
                'DropoutRate1': str(config.DropoutRate1),
                'DropoutRate2': str(config.DropoutRate2), 
                'DropoutRate3': str(config.DropoutRate3),
                'L2Regularization': str(config.L2Regularization),
                'LearningRate': str(config.LearningRate),
                'WeightDecay': str(config.WeightDecay)
            })
            
            print(f"{Fore.YELLOW}⚠️  УВАГА: Metric Learning вимкнено. Використовуємо звичайну класифікацію.{Style.RESET_ALL}")
            print(f"{Fore.CYAN}🏗️  Створення стандартної архітектури класифікації...{Style.RESET_ALL}")
            
            # ТИМЧАСОВО: створюємо стандартну модель класифікації
            model, embedding_model = load_or_create_model(num_classes, (config.ImgDim, config.ImgDim, Colour_Model), config)
            
            print(f"{Fore.GREEN}✅ Стандартна модель створена: {model.input_shape} -> {model.output_shape}{Style.RESET_ALL}")
            
            # Виводимо детальну архітектуру створеної моделі
            print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
            print(f"{Fore.MAGENTA}📋 АРХІТЕКТУРА СТАНДАРТНОЇ МОДЕЛІ{Style.RESET_ALL}")
            print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
            
            print(f"{Fore.YELLOW}🏗️  Головна модель (Classifier):{Style.RESET_ALL}")
            print(f"   📥 Input:  {model.input_shape}")
            print(f"   📤 Output: {model.output_shape}")
            print(f"   ⚙️  Параметри: {model.count_params():,}")
            
            if embedding_model:
                print(f"\n{Fore.YELLOW}🧠 Backbone модель (Embeddings):{Style.RESET_ALL}")
                print(f"   📥 Input:  {embedding_model.input_shape}")
                print(f"   📤 Output: {embedding_model.output_shape}")
                print(f"   ⚙️  Параметри: {embedding_model.count_params():,}")
            
            print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")
        
    else:
        print(f"{Fore.CYAN}🏗️  Створення стандартної моделі класифікації...{Style.RESET_ALL}")
        model = load_or_create_model(model_directory, ModelInst, num_classes, config, Colour_Model)
        
        # Створюємо embedding модель з проміжного шару для аналізу
        print(f"{Fore.YELLOW}🧠 Створення embedding моделі для аналізу...{Style.RESET_ALL}")
        
        # Знаходимо останній шар перед класифікаційним
        for i, layer in enumerate(reversed(model.layers)):
            if 'dense' in layer.name.lower() and layer.output_shape[-1] != num_classes:
                # Знайшли проміжний Dense шар
                embedding_layer_index = len(model.layers) - i - 1
                embedding_model = keras.Model(
                    inputs=model.input, 
                    outputs=model.layers[embedding_layer_index].output,
                    name="feature_extractor"
                )
                print(f"{Fore.GREEN}✅ Embedding модель створена з шару '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
                break
        else:
            # Якщо не знайшли Dense шар, використовуємо GlobalAveragePooling2D
            for i, layer in enumerate(reversed(model.layers)):
                if 'global_average_pooling' in layer.name.lower() or 'flatten' in layer.name.lower():
                    embedding_layer_index = len(model.layers) - i - 1
                    embedding_model = keras.Model(
                        inputs=model.input, 
                        outputs=model.layers[embedding_layer_index].output,
                        name="feature_extractor"
                    )
                    print(f"{Fore.GREEN}✅ Embedding модель створена з шару '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
                    break
            else:
                # Fallback - використовуємо передостанній шар
                embedding_model = keras.Model(
                    inputs=model.input, 
                    outputs=model.layers[-2].output,
                    name="feature_extractor"
                )
                print(f"{Fore.YELLOW}⚠️  Використовую передостанній шар '{model.layers[-2].name}': {embedding_model.output_shape}{Style.RESET_ALL}")



    # === НАЛАШТУВАННЯ CALLBACKS ===
    print(f"\n{Fore.CYAN}🔧 Налаштування callbacks для тренування...{Style.RESET_ALL}")
    
    # ModelCheckpoint - збереження найкращої моделі
    checkpoint_path = os.path.join(model_directory, "best_model.keras")
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor=config.MonitorMetric,
        save_best_only=config.SaveBestOnly,
        restore_best_weights=config.RestoreBestWeights,
        verbose=1,
        mode='min' if 'loss' in config.MonitorMetric else 'max'
    )
    
    # EarlyStopping - зупинка при погіршенні
    early_stopping_callback = keras.callbacks.EarlyStopping(
        monitor=config.MonitorMetric,
        patience=config.EarlyStoppingPatience,
        restore_best_weights=config.RestoreBestWeights,
        verbose=1,
        mode='min' if 'loss' in config.MonitorMetric else 'max'
    )
    
    # ReduceLROnPlateau - зменшення learning rate
    reduce_lr_callback = keras.callbacks.ReduceLROnPlateau(
        monitor=config.MonitorMetric,
        factor=config.ReduceLRFactor,
        patience=config.ReduceLRPatience,
        min_lr=config.LearningRate * 0.001,  # Мінімальний LR
        verbose=1,
        mode='min' if 'loss' in config.MonitorMetric else 'max'
    )
    
    # Створюємо власний callback для контролю навчання
    class TrainingControlCallback(keras.callbacks.Callback):
        def __init__(self, model_directory, embedding_model=None):
            self.model_directory = model_directory
            self.embedding_model = embedding_model
            self.completed_epochs = 0
            
        def on_epoch_end(self, epoch, logs=None):
            self.completed_epochs = epoch + 1
            
            # Отримуємо метрики
            train_loss = logs.get('loss', 0)
            train_accuracy = logs.get('accuracy', 0)
            val_loss = logs.get('val_loss', 0)
            val_accuracy = logs.get('val_accuracy', 0)
            
            # Виводимо прогрес
            print_training_progress(self.completed_epochs, config.Epoh, train_loss, train_accuracy, val_loss, val_accuracy)
            
        def on_train_end(self, logs=None):
            # Вивід підсумку після завершення навчання
            final_train_loss = logs.get('loss', 0)
            final_train_accuracy = logs.get('accuracy', 0)
            final_val_loss = logs.get('val_loss', 0)
            final_val_accuracy = logs.get('val_accuracy', 0)
            
            print_final_summary(self.completed_epochs, final_train_loss, final_train_accuracy, final_val_loss, final_val_accuracy)
            
            # Обчислення загальної точності моделі
            overall_accuracy = (final_train_accuracy + final_val_accuracy) / 2
            
            # Оновлення Settings.txt
            settings_file_path = os.path.join(root_directory, 'Settings.txt')
            update_settings_file(settings_file_path, overall_accuracy)
    
    # Створюємо контрольний callback
    control_callback = TrainingControlCallback(model_directory, embedding_model)
    
    # Список всіх callbacks
    callbacks_list = [
        checkpoint_callback,
        early_stopping_callback, 
        reduce_lr_callback,
        control_callback
    ]
    
    print(f"{Fore.GREEN}✅ Callbacks налаштовані:{Style.RESET_ALL}")
    print(f"   📊 ModelCheckpoint: збереження найкращої моделі ({config.MonitorMetric})")
    print(f"   ⏱️  EarlyStopping: зупинка через {config.EarlyStoppingPatience} епох без покращення")
    print(f"   📉 ReduceLR: зменшення LR в {config.ReduceLRFactor} разів через {config.ReduceLRPatience} епох")
    print(f"   🎯 Monitor: {config.MonitorMetric}")

    # === НАВЧАННЯ МОДЕЛІ ===
    try:
        print(f"\n{Fore.CYAN}🎯 Початок навчання з callbacks (Ctrl+C для аварійного збереження)...{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}⚙️  Параметри навчання:{Style.RESET_ALL}")
        print(f"   📊 Epochs: {config.Epoh}")
        print(f"   📦 Batch Size: {config.BatchSize}")
        print(f"   🎯 Learning Rate: {config.LearningRate}")
        print(f"   🛡️  Dropout: {config.DropoutRate1}/{config.DropoutRate2}/{config.DropoutRate3}")
        print(f"   🔄 L2 Regularization: {config.L2Regularization}")
        
        try:
            # Основне навчання з callbacks
            history = model.fit(
                train_dataset,
                validation_data=test_dataset,
                epochs=config.Epoh,
                callbacks=callbacks_list,
                verbose=0  # Використовуємо власний вивід через callback
            )
            
            # Перевіряємо, чи було зупинено раніше
            completed_epochs = len(history.history['loss'])
            print(f"\n{Fore.GREEN}✅ Навчання завершено після {completed_epochs} епох{Style.RESET_ALL}")
            
        except KeyboardInterrupt:
            print(f"\n{Fore.YELLOW}⚠️  Навчання перервано користувачем!{Style.RESET_ALL}")
            print(f"{Fore.CYAN}💾 Виконую аварійне збереження...{Style.RESET_ALL}")
            
            # Аварійне збереження поточної моделі
            try:
                # Збереження основної моделі
                emergency_model_path = os.path.join(model_directory, f"emergency_save_interrupted.keras")
                model.save(emergency_model_path)
                print(f"{Fore.GREEN}✅ Аварійна модель збережена: {emergency_model_path}{Style.RESET_ALL}")
                
                # Збереження стандартних файлів
                standard_model_path = os.path.join(model_directory, "model.keras")
                standard_model_h5_path = os.path.join(model_directory, "model.h5")
                model.save(standard_model_path)
                model.save(standard_model_h5_path)
                print(f"{Fore.GREEN}✅ Стандартні файли моделі оновлені{Style.RESET_ALL}")
                
                # Збереження embedding моделі якщо є
                if embedding_model is not None:
                    embedding_emergency_path = os.path.join(model_directory, "embedding_emergency_save.keras")
                    embedding_model.save(embedding_emergency_path)
                    
                    embedding_standard_path = os.path.join(model_directory, "embedding_model.keras")
                    embedding_standard_h5_path = os.path.join(model_directory, "embedding_model.h5")
                    embedding_model.save(embedding_standard_path)
                    embedding_model.save(embedding_standard_h5_path)
                    print(f"{Fore.GREEN}✅ Embedding модель збережена{Style.RESET_ALL}")
                    
            except Exception as save_error:
                print(f"{Fore.RED}❌ Помилка аварійного збереження: {save_error}{Style.RESET_ALL}")
            
            # Повертаємо модель
            return model, embedding_model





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
        
        # Збереження embedding моделі (як для Metric Learning, так і для стандартної моделі)
        if embedding_model is not None:
            embedding_model_path = os.path.join(model_directory, "embedding_model.keras")
            embedding_model_h5_path = os.path.join(model_directory, "embedding_model.h5")
            
            embedding_model.save(embedding_model_path)
            embedding_model.save(embedding_model_h5_path)
            
            print(f"{Fore.CYAN}🧠 Embedding model saved successfully to:{Style.RESET_ALL}")
            print(f"{Fore.GREEN} ├── {embedding_model_path} (.keras){Style.RESET_ALL}")
            print(f"{Fore.GREEN} └── {embedding_model_h5_path} (.h5){Style.RESET_ALL}")
        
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
    
    # Аналіз embeddings та генерація графіків (для всіх типів моделей)
    if embedding_model is not None:
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        if config.UseMetricLearning:
            print(f"{Fore.GREEN}🎯 АНАЛІЗ METRIC LEARNING{Style.RESET_ALL}")
        else:
            print(f"{Fore.GREEN}📊 АНАЛІЗ FEATURES ТА ВІЗУАЛІЗАЦІЯ{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        
        try:
            # Створюємо аналізатор
            from embedding_analyzer import EmbeddingAnalyzer
            
            # Передаємо назви класів до аналізатора
            class_names = Labels  # Використовуємо справжні назви класів
            analyzer = EmbeddingAnalyzer(embedding_model, class_names=class_names)
            
            # Якщо images_array не визначена (при завантаженні існуючої моделі), отримуємо дані з датасету
            if 'images_array' not in locals():
                print(f"{Fore.YELLOW}📥 Завантаження даних для аналізу з датасету...{Style.RESET_ALL}")
                
                # Отримуємо зображення та мітки з train_dataset
                all_images = []
                all_labels = []
                
                # Беремо обмежену кількість даних для аналізу
                batch_count = 0
                max_batches = 10  # Обмежуємо кількість батчів
                
                for batch_images, batch_labels in train_dataset:
                    if batch_count >= max_batches:
                        break
                    all_images.append(batch_images.numpy())
                    all_labels.append(batch_labels.numpy())
                    batch_count += 1
                
                images_array = np.concatenate(all_images, axis=0)
                labels_array = np.concatenate(all_labels, axis=0)
                
                print(f"{Fore.GREEN}✅ Завантажено {images_array.shape[0]} зображень для аналізу{Style.RESET_ALL}")
            
            # Беремо частину даних для аналізу
            analysis_size = min(200, len(images_array))
            analysis_images = images_array[:analysis_size]
            analysis_labels = labels_array[:analysis_size]
            
            print(f"{Fore.CYAN}📊 Обчислення embeddings для {analysis_size} зображень...{Style.RESET_ALL}")
            embeddings = analyzer.compute_embeddings(analysis_images, analysis_labels)
            
            # Аналіз розподілу
            print(f"{Fore.CYAN}📈 Аналіз розподілу embeddings...{Style.RESET_ALL}")
            distribution_stats = analyzer.analyze_embedding_distribution(
                save_path=os.path.join(model_directory, "embedding_distribution.png")
            )
            
            # Аналіз центрів класів з назвами
            print(f"{Fore.CYAN}🎯 Аналіз центрів класів...{Style.RESET_ALL}")
            centers, class_stats, inter_distances = analyzer.compute_class_centers()
            
            # Виводимо статистики з назвами класів
            print(f"\n{Fore.YELLOW}📊 Статистики класів:{Style.RESET_ALL}")
            for class_idx in sorted(class_stats.keys()):
                class_name = class_names[int(class_idx)] if int(class_idx) < len(class_names) else f"Клас_{int(class_idx)}"
                stats = class_stats[class_idx]
                print(f"{Fore.GREEN}  📋 {class_name} (Клас {int(class_idx)}):{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Кількість: {stats['count']}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Середня внутрішня відстань: {stats['mean_intra_distance']:.4f}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Стандартне відхилення: {stats['std_intra_distance']:.4f}{Style.RESET_ALL}")
            
            # Міжкласові відстані з назвами
            print(f"\n{Fore.YELLOW}📏 Міжкласові відстані:{Style.RESET_ALL}")
            for (class1, class2), distance in inter_distances.items():
                name1 = class_names[int(class1)] if int(class1) < len(class_names) else f"Клас_{int(class1)}"
                name2 = class_names[int(class2)] if int(class2) < len(class_names) else f"Клас_{int(class2)}"
                print(f"{Fore.CYAN}  {name1} ↔ {name2}: {distance:.4f}{Style.RESET_ALL}")
            
            # Якість кластеризації
            print(f"{Fore.CYAN}🔍 Оцінка якості кластеризації...{Style.RESET_ALL}")
            clustering_metrics = analyzer.analyze_clustering_quality()
            
            # Створюємо heatmap подібності з назвами класів
            print(f"{Fore.CYAN}🔥 Створення heatmap подібності з назвами класів...{Style.RESET_ALL}")
            analyzer.create_similarity_heatmap(
                max_samples=min(100, analysis_size),
                save_path=os.path.join(model_directory, "similarity_heatmap.png")
            )
            
            # Створюємо звіт з назвами класів
            print(f"{Fore.CYAN}📋 Генерація повного звіту з назвами класів...{Style.RESET_ALL}")
            if config.UseMetricLearning:
                report_dir = os.path.join(model_directory, "metric_learning_analysis")
            else:
                report_dir = os.path.join(model_directory, "feature_analysis")
            analyzer.generate_comprehensive_report(report_dir)
            
            # Виводимо ключові метрики
            print(f"\n{Fore.YELLOW}📊 КЛЮЧОВІ МЕТРИКИ:{Style.RESET_ALL}")
            if config.UseMetricLearning:
                print(f"{Fore.GREEN}  ✨ Embedding розмірність: {config.EmbeddingDim}{Style.RESET_ALL}")
            else:
                print(f"{Fore.GREEN}  ✨ Feature розмірність: {embedding_model.output_shape[-1]}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}  ✨ Кількість класів: {len(np.unique(analysis_labels))}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}  ✨ Назви класів: {', '.join(class_names[:5])}{'...' if len(class_names) > 5 else ''}{Style.RESET_ALL}")
            if 'silhouette_true_labels' in clustering_metrics:
                print(f"{Fore.GREEN}  ✨ Silhouette Score: {clustering_metrics['silhouette_true_labels']:.4f}{Style.RESET_ALL}")
            if 'adjusted_rand_index' in clustering_metrics:
                print(f"{Fore.GREEN}  ✨ Adjusted Rand Index: {clustering_metrics['adjusted_rand_index']:.4f}{Style.RESET_ALL}")
            
            print(f"\n{Fore.CYAN}📁 СТВОРЕНІ ФАЙЛИ АНАЛІЗУ:{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  🖼️  embedding_distribution.png - розподіл features{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  🔥 similarity_heatmap.png - матриця подібності з назвами{Style.RESET_ALL}")
            if config.UseMetricLearning:
                print(f"{Fore.YELLOW}  📁 metric_learning_analysis/ - повний звіт з назвами класів{Style.RESET_ALL}")
            else:
                print(f"{Fore.YELLOW}  📁 feature_analysis/ - повний звіт з аналізом features{Style.RESET_ALL}")
            
        except Exception as e:
            if config.UseMetricLearning:
                print(f"{Fore.RED}❌ Помилка при аналізі Metric Learning: {e}{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}❌ Помилка при аналізі features: {e}{Style.RESET_ALL}")
            import traceback
            traceback.print_exc()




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
        Start_URL = os.path.join("E:\\PROGRAM\\DataSet\\HD1010S")  # Замість цього може бути динамічний шлях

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
