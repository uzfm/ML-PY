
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
import gc
import copy
import contextlib
import io
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from keras.applications import ResNet50
from keras import layers, models, mixed_precision
import keras
import sys
import professional_training

try:
    from efficient_data_loader import create_efficient_datasets, EfficientDataGenerator
except Exception:
    create_efficient_datasets = None
    EfficientDataGenerator = None


Labels = []  # Зберігаємо мітки


class PreviousModelBackupError(RuntimeError):
    """Stops incompatible training when the previous trainable model is not safe."""


def release_tensorflow_resources(*objects):
    """Force release of TensorFlow/Keras objects and cached GPU memory."""
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    try:
        gc.collect()
    except Exception:
        pass

class Config:
    def __init__(self, dictionary):
        # Оголошуємо параметри конфігурації з безпечним парсингом
        self.Device = str(dictionary.get('Device', 'B1S2'))
        self.Epoh = self._safe_int(dictionary.get('Epochs', '20'))
        self.BatchSize = self._safe_int(dictionary.get('BatchSize', '32'))
        self.Colour = str(dictionary.get('Colour', 'RGB'))
        self.ImgDim = self._safe_int(dictionary.get('ImgDim', '100'))
        self.ValidSplit = self._safe_float(dictionary.get('ValidSplit', '0.1'))
        # Validation and test use the same percentage by design. Keep accepting
        # the legacy TestSplit key, but never allow it to drift from ValidSplit.
        self.TestSplit = self.ValidSplit
        self.SplitMode = str(
            dictionary.get('SplitMode', 'stratified_random')
        ).strip().lower()
        self.UseValidationPath = self._safe_bool(
            dictionary.get('UseValidationPath', False)
        )
        self.ValidationPath = str(dictionary.get('ValidationPath', '')).strip()
        self.UseTestPath = self._safe_bool(
            dictionary.get('UseTestPath', False)
        )
        self.TestPath = str(dictionary.get('TestPath', '')).strip()
        self.UseSharedValidationTestPath = self._safe_bool(
            dictionary.get('UseSharedValidationTestPath', False)
        )
        if self.UseSharedValidationTestPath:
            self.UseValidationPath = True
            self.UseTestPath = True
            shared_path = self.ValidationPath or self.TestPath
            self.ValidationPath = shared_path
            self.TestPath = shared_path
        self.GroupSource = str(dictionary.get('GroupSource', 'parent_folder')).strip().lower()
        self.GroupRegex = str(
            dictionary.get(
                'GroupRegex',
                r'^(?P<group>.+?)(?:[_-](?:frame|image|img)\d+)$'
            )
        )
        self.RandomSeed = self._safe_int(dictionary.get('RandomSeed', '42'))
        self.ClassWeightMode = str(
            dictionary.get('ClassWeightMode', 'auto')
        ).strip().lower()
        self.TrainingMode = str(
            dictionary.get('TrainingMode', 'normal')
        ).strip().lower()
        self.ChooseModeMl = str(dictionary.get('ChooseModeMl', 'BalancedCNN'))
        self.WeightSource = str(dictionary.get('WeightSource', '')).strip()
        initialization = str(
            dictionary.get("Initialization", "From Scratch")
        ).strip().lower().replace("-", "_").replace(" ", "_")
        self.Initialization = {
            "from_scratch": "from_scratch",
            "pretrained_+_fine_tuning": "pretrained_finetune",
            "pretrained_fine_tuning": "pretrained_finetune",
            "pretrained_finetune": "pretrained_finetune",
        }.get(initialization, initialization)

        automatic_profiles = {
            "quick": {
                "LearningRate": 0.001,
                "WeightDecay": 0.00001,
                "DropoutRate1": 0.05,
                "DropoutRate2": 0.10,
                "DropoutRate3": 0.20,
                "L2Regularization": 0.00001,
                "ReduceLRPatience": 3,
                "ReduceLRFactor": 0.5,
            },
            "normal": {
                "LearningRate": 0.0005,
                "WeightDecay": 0.0001,
                "DropoutRate1": 0.10,
                "DropoutRate2": 0.20,
                "DropoutRate3": 0.30,
                "L2Regularization": 0.0001,
                "ReduceLRPatience": 5,
                "ReduceLRFactor": 0.5,
            },
            "accurate": {
                "LearningRate": 0.0003,
                "WeightDecay": 0.0001,
                "DropoutRate1": 0.10,
                "DropoutRate2": 0.15,
                "DropoutRate3": 0.25,
                "L2Regularization": 0.0001,
                "ReduceLRPatience": 7,
                "ReduceLRFactor": 0.5,
            },
        }
        profile = automatic_profiles.get(
            self.TrainingMode, automatic_profiles["normal"]
        )
        self.DropoutRate1 = self._safe_float(
            dictionary.get("DropoutRate1", profile["DropoutRate1"])
        )
        self.DropoutRate2 = self._safe_float(
            dictionary.get("DropoutRate2", profile["DropoutRate2"])
        )
        self.DropoutRate3 = self._safe_float(
            dictionary.get("DropoutRate3", profile["DropoutRate3"])
        )
        self.L2Regularization = self._safe_float(
            dictionary.get("L2Regularization", profile["L2Regularization"])
        )
        self.LearningRate = self._safe_float(
            dictionary.get("LearningRate", profile["LearningRate"])
        )
        self.WeightDecay = self._safe_float(
            dictionary.get("WeightDecay", profile["WeightDecay"])
        )
        self.ReduceLRPatience = self._safe_int(
            dictionary.get("ReduceLRPatience", profile["ReduceLRPatience"])
        )
        self.ReduceLRFactor = self._safe_float(
            dictionary.get("ReduceLRFactor", profile["ReduceLRFactor"])
        )
        self.MonitorMetric = "val_loss"
        self.SaveBestOnly = True
        self.RestoreBestWeights = True
        self.Colour = self.Colour.strip().upper()
        self.ChooseModeMl = self.ChooseModeMl.strip()
        self.validate()

    def validate(self):
        errors = []
        if self.Epoh <= 0:
            errors.append("Epochs must be greater than 0.")
        if self.BatchSize <= 0:
            errors.append("BatchSize must be greater than 0.")
        if self.ImgDim < 16:
            errors.append("ImgDim must be at least 16.")
        if self.Colour not in {"RGB", "GRAY"}:
            errors.append("Colour must be RGB or GRAY.")
        if not 0 < self.ValidSplit < 1:
            errors.append("ValidSplit must be between 0 and 1.")
        if not 0 < self.TestSplit < 1:
            errors.append("TestSplit must be between 0 and 1.")
        if self.ValidSplit + self.TestSplit >= 1:
            errors.append("ValidSplit + TestSplit must be less than 1.")
        if self.SplitMode not in {"group", "stratified_random", "external_paths"}:
            errors.append(
                "SplitMode must be stratified_random or external_paths."
            )
        if self.SplitMode == "external_paths":
            if self.UseValidationPath and not self.ValidationPath:
                errors.append(
                    "ValidationPath is required when UseValidationPath is enabled."
                )
            if self.UseTestPath and not self.TestPath:
                errors.append(
                    "TestPath is required when UseTestPath is enabled."
                )
        if self.GroupSource not in {"parent_folder", "filename_regex"}:
            errors.append("GroupSource must be parent_folder or filename_regex.")
        if self.SplitMode == "group" and self.GroupSource == "filename_regex":
            try:
                pattern = re.compile(self.GroupRegex)
                if "group" not in pattern.groupindex and pattern.groups < 1:
                    errors.append(
                        "GroupRegex must contain (?P<group>...) or a capture group."
                    )
            except re.error as exc:
                errors.append(f"GroupRegex is invalid: {exc}")
        if self.RandomSeed < 0:
            errors.append("RandomSeed must be 0 or greater.")
        if self.ClassWeightMode not in {"auto", "none"}:
            errors.append("ClassWeightMode must be auto or none.")
        if self.TrainingMode not in {"quick", "normal", "accurate", "user"}:
            errors.append(
                "TrainingMode must be quick, normal, accurate, or user."
            )
        supported_modes = {
            "fastcnn", "modelinst1", "fast", "швидка",
            "balancedcnn", "modelinst", "balanced", "normal", "збалансована",
            "complexcnn", "resnet50", "complex", "складна",
            "mobilenetv4", "mobilenetv4-conv-small",
            "mobilenetv4_conv_small", "mobilenet-v4",
            "convnext-atto", "convnext_atto", "convnextatto",
            "efficientnetb0", "efficientnet-b0", "efficientnet_b0",
            "efficientnet", "factory",
            "resnet18", "resnet-18", "resnet_18",
            "modelbeans", "resfast64",
        }
        if self.ChooseModeMl.lower() not in supported_modes:
            errors.append(
                "ChooseModeMl must select FastCNN, BalancedCNN, ComplexCNN, "
                "MobileNetV4, ConvNeXt-Atto, EfficientNet-B0, ResNet18, or ModelBEANS."
            )
        if self.Initialization not in {"from_scratch", "pretrained_finetune"}:
            errors.append(
                "Initialization must be From Scratch or Pretrained + Fine-tuning."
            )
        pretrained_supported = {
            "efficientnetb0", "efficientnet-b0", "efficientnet_b0",
            "efficientnet", "factory",
        }
        if (
            self.Initialization == "pretrained_finetune"
            and self.ChooseModeMl.lower() not in pretrained_supported
        ):
            errors.append(
                "Pretrained + Fine-tuning is available only for EfficientNet-B0. "
                "The other listed architectures use custom definitions without "
                "compatible official pretrained weights."
            )
        standard_models = {
            "mobilenetv4", "mobilenetv4-conv-small",
            "mobilenetv4_conv_small", "mobilenet-v4",
            "convnext-atto", "convnext_atto", "convnextatto",
            "efficientnetb0", "efficientnet-b0", "efficientnet_b0",
            "efficientnet", "factory",
            "resnet18", "resnet-18", "resnet_18",
        }
        if (
            self.ChooseModeMl.lower()
            in standard_models
            and self.ImgDim < 32
        ):
            errors.append(
                f"{self.ChooseModeMl} requires ImgDim of at least 32."
            )
        if not self.Device.strip():
            errors.append("Device cannot be empty.")
        if self.LearningRate <= 0:
            errors.append("LearningRate must be greater than 0.")
        if self.WeightDecay < 0:
            errors.append("WeightDecay cannot be negative.")
        if self.L2Regularization < 0:
            errors.append("L2Regularization cannot be negative.")
        for name in ("DropoutRate1", "DropoutRate2", "DropoutRate3"):
            value = getattr(self, name)
            if not 0 <= value < 1:
                errors.append(f"{name} must be in the range 0 <= value < 1.")
        if self.MonitorMetric not in {"val_loss", "val_accuracy"}:
            errors.append("MonitorMetric must be val_loss or val_accuracy.")
        if self.ReduceLRPatience <= 0:
            errors.append("ReduceLRPatience must be greater than 0.")
        if not 0 < self.ReduceLRFactor < 1:
            errors.append("ReduceLRFactor must be between 0 and 1.")
        if errors:
            raise ValueError("Invalid training settings:\n- " + "\n- ".join(errors))
        return True

    def _safe_int(self, value, default=0):
        """Безпечне перетворення в int"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0] if value else str(default)
            return int(clean_value)
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Failed to convert '{value}' to int, using {default}{Style.RESET_ALL}")
            return default

    def _safe_float(self, value, default=0.0):
        """Безпечне перетворення в float"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0].replace(',', '.') if value else str(default)
            return float(clean_value)
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Failed to convert '{value}' to float, using {default}{Style.RESET_ALL}")
            return default

    def _safe_bool(self, value, default=False):
        """Безпечне перетворення в bool"""
        try:
            # Очищуємо значення від можливих зайвих символів
            clean_value = str(value).split()[0].lower() if value else str(default).lower()
            return clean_value in ['true', '1', 'yes', 'on']
        except (ValueError, TypeError):
            print(f"{Fore.YELLOW}⚠️ Failed to convert '{value}' to bool, using {default}{Style.RESET_ALL}")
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
                            print(f"{Fore.YELLOW}⚠️ Skipping invalid line: {line}{Style.RESET_ALL}")
                    
        # Return dictionary after successful read
        print(f"{Fore.GREEN}✅📝 Successfully read configuration from '{file_path}'.{Style.RESET_ALL}")
        print(f"{Fore.CYAN}📋 Found {len(dictionary)} configuration parameters{Style.RESET_ALL}")
        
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
                print(f"   📋 {subdirectory}: {len(all_files)} -> limited to {class_size}")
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
    
    print(f"{Fore.CYAN}📊 Dataset analysis:{Style.RESET_ALL}")
    print(f"   📈 Total images: {total_images}")
    print(f"   📋 Largest class: {max_class_size} images")
    
    if max_per_class:
        print(f"{Fore.YELLOW}⚠️  Limit: maximum {max_per_class} images per class{Style.RESET_ALL}")
    
    # Вирішуємо, який метод використовувати (використовуємо конфігуровані пороги)
    use_efficient = (
        config.UseEfficientLoader and 
        (total_images > config.EfficientLoaderMinTotal or max_class_size > config.EfficientLoaderMinClass)
    )
    
    print(f"{Fore.CYAN}🔧 Efficient loader thresholds:{Style.RESET_ALL}")
    print(f"   📊 Total images: >{config.EfficientLoaderMinTotal}")
    print(f"   📋 Images per class: >{config.EfficientLoaderMinClass}")
    
    if use_efficient:
        if create_efficient_datasets is None:
            print(f"{Fore.YELLOW}⚠️  Efficient loader module not available, falling back to standard loading{Style.RESET_ALL}")
            return create_datasets_legacy(root_directory, config)
        print(f"{Fore.GREEN}🚀 Using EFFICIENT loading (large dataset){Style.RESET_ALL}")
        
        return create_efficient_datasets(root_directory, config)
    else:
        print(f"{Fore.BLUE}📁 Using STANDARD loading (small dataset){Style.RESET_ALL}")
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
    Labels.clear()

    # Пройдіться по всіх піддиректоріях у кореневій директорії
    for subdirectory in sorted(os.listdir(root_directory), key=str.lower):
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
            for file in sorted(os.listdir(subdirectory_path), key=str.lower):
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
        print(f"{Fore.CYAN}{'🎨 [AUGMENTATION]':<25}{Fore.GREEN}AUTOMATIC (flip, brightness, contrast, rotation, zoom){Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'⚡ [LOADING]':<25}{Fore.GREEN}EFFICIENT (batch loading){Style.RESET_ALL}")
        
    else:  # Звичайне завантаження  
        train_dataset, test_dataset = result
        
        # Для звичайного завантаження використовуємо старий спосіб
        # Тут потрібно буде додати логіку підрахунку, якщо це необхідно
        print(f"{Fore.YELLOW}{'🧠 [TRAIN SET]':<25}{Fore.MAGENTA}{'(calculating...)'}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'⚡ [TEST SET]':<25}{Fore.MAGENTA}{'(calculating...)'}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'🎨 [AUGMENTATION]':<25}{Fore.GREEN}STRONG (flip, brightness, contrast, saturation, zoom){Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'⚡ [LOADING]':<25}{Fore.BLUE}STANDARD (in-memory){Style.RESET_ALL}")
    
    print(f"{Fore.CYAN}{'='*50}")  

def _make_optimizer(config, learning_rate=None):
    learning_rate = (
        config.LearningRate if learning_rate is None else learning_rate
    )
    if config.WeightDecay > 0:
        experimental = getattr(keras.optimizers, "experimental", None)
        adamw = getattr(experimental, "AdamW", None) if experimental else None
        if adamw is not None:
            return adamw(
                learning_rate=learning_rate,
                weight_decay=config.WeightDecay,
            )
    return keras.optimizers.Adam(learning_rate=learning_rate)


def _compile_classifier(model, config, learning_rate=None):
    model.compile(
        optimizer=_make_optimizer(config, learning_rate),
        loss=keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )
    return model


def _regularizer(config):
    if config.L2Regularization <= 0:
        return None
    return keras.regularizers.l2(config.L2Regularization)


def ModelInst1(num_classes, config):
    """FastCNN v2: compact classifier for low-latency experiments."""
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    x = inputs
    for index, filters in enumerate((16, 32, 64), start=1):
        x = layers.Conv2D(
            filters,
            3,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizer,
            name=f"fast_conv_{index}",
        )(x)
        x = layers.BatchNormalization(name=f"fast_bn_{index}")(x)
        x = layers.Activation("relu", name=f"fast_relu_{index}")(x)
        if index == 1 and config.DropoutRate1 > 0:
            x = layers.SpatialDropout2D(
                config.DropoutRate1, name="fast_dropout_1"
            )(x)
        if index == 2 and config.DropoutRate2 > 0:
            x = layers.SpatialDropout2D(
                config.DropoutRate2, name="fast_dropout_2"
            )(x)
    x = layers.GlobalAveragePooling2D(name="fast_pool")(x)
    x = layers.Dense(
        96,
        activation="relu",
        kernel_regularizer=regularizer,
        name="fast_features",
    )(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(config.DropoutRate3, name="fast_dropout_3")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name="fast_cnn_v2"), config
    )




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


def _residual_block(
    x,
    filters,
    stride,
    name,
    regularizer,
    dropout_rate,
):
    shortcut = x
    y = layers.Conv2D(
        filters,
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_conv_1",
    )(x)
    y = layers.BatchNormalization(name=f"{name}_bn_1")(y)
    y = layers.Activation("relu", name=f"{name}_relu_1")(y)
    y = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_conv_2",
    )(y)
    y = layers.BatchNormalization(name=f"{name}_bn_2")(y)
    if stride != 1 or int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(
            filters,
            1,
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizer,
            name=f"{name}_projection",
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_projection_bn")(
            shortcut
        )
    x = layers.Add(name=f"{name}_add")([shortcut, y])
    x = layers.Activation("relu", name=f"{name}_out")(x)
    if dropout_rate > 0:
        x = layers.SpatialDropout2D(
            dropout_rate, name=f"{name}_dropout"
        )(x)
    return x


def _residual_classifier(
    num_classes,
    config,
    *,
    model_name,
    stem_filters,
    stage_blocks,
    dense_units,
):
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    # Input is already normalized to 0..1 by the single shared loader.
    x = layers.Conv2D(
        stem_filters,
        5,
        strides=2,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name="stem_conv",
    )(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    if config.DropoutRate1 > 0:
        x = layers.SpatialDropout2D(
            config.DropoutRate1, name="stem_dropout"
        )(x)

    for stage_index, (filters, blocks) in enumerate(stage_blocks, start=1):
        for block_index in range(1, blocks + 1):
            x = _residual_block(
                x,
                filters,
                2 if block_index == 1 and stage_index > 1 else 1,
                f"stage_{stage_index}_block_{block_index}",
                regularizer,
                config.DropoutRate2 if block_index == blocks else 0.0,
            )
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=regularizer,
        name="features",
    )(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(config.DropoutRate3, name="head_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name=model_name), config
    )


def ModelInst(num_classes, config):
    """BalancedCNN v2: default residual classifier."""
    return _residual_classifier(
        num_classes,
        config,
        model_name="balanced_cnn_v2",
        stem_filters=32,
        stage_blocks=((32, 1), (64, 1), (128, 2)),
        dense_units=128,
    )


def ModelComplex(num_classes, config):
    """ComplexCNN v2: deeper model for larger, diverse datasets."""
    return _residual_classifier(
        num_classes,
        config,
        model_name="complex_cnn_v2",
        stem_filters=48,
        stage_blocks=((48, 2), (96, 2), (192, 2), (256, 2)),
        dense_units=256,
    )


def _conv_bn_activation(
    x,
    filters,
    kernel_size,
    stride,
    name,
    regularizer,
    activation="relu",
):
    x = layers.Conv2D(
        filters,
        kernel_size,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation(activation, name=f"{name}_{activation}")(x)


def _mobilenet_v4_uib(
    x,
    filters,
    stride,
    expand_ratio,
    start_dw_kernel,
    middle_dw_kernel,
    name,
    regularizer,
):
    """MobileNetV4 Universal Inverted Bottleneck, channels-last."""
    shortcut = x
    input_filters = int(x.shape[-1])
    if start_dw_kernel:
        x = layers.DepthwiseConv2D(
            start_dw_kernel,
            strides=1,
            padding="same",
            use_bias=False,
            depthwise_regularizer=regularizer,
            name=f"{name}_start_dw",
        )(x)
        x = layers.BatchNormalization(name=f"{name}_start_dw_bn")(x)

    expanded_filters = max(8, int(round(input_filters * expand_ratio)))
    x = _conv_bn_activation(
        x,
        expanded_filters,
        1,
        1,
        f"{name}_expand",
        regularizer,
    )
    if middle_dw_kernel:
        x = layers.DepthwiseConv2D(
            middle_dw_kernel,
            strides=stride,
            padding="same",
            use_bias=False,
            depthwise_regularizer=regularizer,
            name=f"{name}_middle_dw",
        )(x)
        x = layers.BatchNormalization(name=f"{name}_middle_dw_bn")(x)
        x = layers.Activation("relu", name=f"{name}_middle_dw_relu")(x)
    elif stride != 1:
        x = layers.AveragePooling2D(
            pool_size=stride,
            strides=stride,
            padding="same",
            name=f"{name}_downsample",
        )(x)

    x = layers.Conv2D(
        filters,
        1,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_project",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_project_bn")(x)
    if stride == 1 and input_filters == filters:
        x = layers.Add(name=f"{name}_add")([shortcut, x])
    return x


def ModelMobileNetV4(num_classes, config):
    """Official MobileNetV4-Conv-Small block specification, from scratch."""
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    x = inputs
    for index, (kernel, stride, filters) in enumerate(
        ((3, 2, 32), (3, 2, 32), (1, 1, 32), (3, 2, 96), (1, 1, 64)),
        start=1,
    ):
        x = _conv_bn_activation(
            x,
            filters,
            kernel,
            stride,
            f"mnv4_stem_{index}",
            regularizer,
        )

    uib_specs = (
        (96, 2, 3.0, 5, 5),
        (96, 1, 2.0, 0, 3),
        (96, 1, 2.0, 0, 3),
        (96, 1, 2.0, 0, 3),
        (96, 1, 2.0, 0, 3),
        (96, 1, 4.0, 3, 0),
        (128, 2, 6.0, 3, 3),
        (128, 1, 4.0, 5, 5),
        (128, 1, 4.0, 0, 5),
        (128, 1, 3.0, 0, 5),
        (128, 1, 4.0, 0, 3),
        (128, 1, 4.0, 0, 3),
    )
    for index, spec in enumerate(uib_specs, start=1):
        x = _mobilenet_v4_uib(
            x,
            *spec,
            name=f"mnv4_uib_{index}",
            regularizer=regularizer,
        )
    x = _conv_bn_activation(
        x, 960, 1, 1, "mnv4_head", regularizer
    )
    x = layers.GlobalAveragePooling2D(name="mnv4_global_pool")(x)
    x = layers.Reshape((1, 1, 960), name="mnv4_head_reshape")(x)
    x = _conv_bn_activation(
        x, 1280, 1, 1, "mnv4_final", regularizer
    )
    x = layers.Flatten(name="features")(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(config.DropoutRate3, name="mnv4_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizer,
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(
            inputs,
            outputs,
            name="mobilenet_v4_conv_small_classifier",
        ),
        config,
    )


@tf.keras.utils.register_keras_serializable(package="MLMicrOptik")
class LayerScale(layers.Layer):
    """Serializable per-channel scale used by the standard ConvNeXt block."""

    def __init__(self, initial_value=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.initial_value = float(initial_value)

    def build(self, input_shape):
        self.gamma = self.add_weight(
            name="gamma",
            shape=(int(input_shape[-1]),),
            initializer=keras.initializers.Constant(self.initial_value),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.gamma

    def get_config(self):
        config = super().get_config()
        config.update({"initial_value": self.initial_value})
        return config


def _convnext_block(x, filters, name, regularizer):
    shortcut = x
    x = layers.DepthwiseConv2D(
        7,
        padding="same",
        depthwise_regularizer=regularizer,
        name=f"{name}_depthwise",
    )(x)
    x = layers.LayerNormalization(
        epsilon=1e-6, name=f"{name}_norm"
    )(x)
    x = layers.Dense(
        4 * filters,
        kernel_regularizer=regularizer,
        name=f"{name}_expand",
    )(x)
    x = layers.Activation("gelu", name=f"{name}_gelu")(x)
    x = layers.Dense(
        filters,
        kernel_regularizer=regularizer,
        name=f"{name}_project",
    )(x)
    x = LayerScale(name=f"{name}_layer_scale")(x)
    return layers.Add(name=f"{name}_add")([shortcut, x])


def ModelConvNeXtAtto(num_classes, config):
    """ConvNeXt-Atto (depths 2/2/6/2, dims 40/80/160/320)."""
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    x = layers.Conv2D(
        40,
        4,
        strides=4,
        padding="valid",
        kernel_regularizer=regularizer,
        name="convnext_stem_conv",
    )(inputs)
    x = layers.LayerNormalization(
        epsilon=1e-6, name="convnext_stem_norm"
    )(x)
    for stage_index, (depth, filters) in enumerate(
        zip((2, 2, 6, 2), (40, 80, 160, 320)),
        start=1,
    ):
        if stage_index > 1:
            x = layers.LayerNormalization(
                epsilon=1e-6,
                name=f"convnext_down_{stage_index}_norm",
            )(x)
            x = layers.Conv2D(
                filters,
                2,
                strides=2,
                padding="valid",
                kernel_regularizer=regularizer,
                name=f"convnext_down_{stage_index}_conv",
            )(x)
        for block_index in range(1, depth + 1):
            x = _convnext_block(
                x,
                filters,
                f"convnext_stage_{stage_index}_block_{block_index}",
                regularizer,
            )
    x = layers.GlobalAveragePooling2D(name="convnext_global_pool")(x)
    x = layers.LayerNormalization(
        epsilon=1e-6, name="features"
    )(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(config.DropoutRate3, name="convnext_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizer,
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name="convnext_atto_classifier"),
        config,
    )


def ModelEfficientNetB0(num_classes, config):
    """Canonical Keras EfficientNet-B0 classifier with optional ImageNet weights."""
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    if channels == 1:
        x = layers.Concatenate(name="efficientnet_gray_to_rgb")(
            [inputs, inputs, inputs]
        )
    else:
        x = inputs

    # The shared loader supplies float32 images in the 0..1 range. The
    # canonical Keras EfficientNet contains its own 1/255 preprocessing layer,
    # so restore the expected 0..255 range before entering the backbone.
    x = layers.Rescaling(255.0, name="efficientnet_input_adapter")(x)
    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights=(
            "imagenet"
            if config.Initialization == "pretrained_finetune"
            else None
        ),
        input_shape=(config.ImgDim, config.ImgDim, 3),
        pooling="avg",
    )
    # TensorFlow/Keras 2.10 stores the ImageNet preprocessing multiplier in
    # Rescaling.scale as an EagerTensor. Inference works, but the legacy Keras
    # JSON serializer then crashes at ModelCheckpoint. A plain Python list is
    # numerically identical and makes full-model save/load reliable.
    for backbone_layer in backbone.submodules:
        if isinstance(backbone_layer, layers.Rescaling):
            scale = getattr(backbone_layer, "scale", None)
            if tf.is_tensor(scale):
                scale_value = scale.numpy()
                backbone_layer.scale = (
                    scale_value.item()
                    if scale_value.ndim == 0
                    else scale_value.tolist()
                )
    backbone._name = "efficientnet_b0_backbone"
    if config.Initialization == "pretrained_finetune":
        backbone.trainable = False
    x = backbone(x)
    # Keep a stable top-level feature endpoint for the independent embedding
    # report. Nested application layers are intentionally treated as an
    # implementation detail.
    x = layers.Activation("linear", name="features")(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(
            config.DropoutRate3,
            name="efficientnet_head_dropout",
        )(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizer,
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name="efficientnet_b0_classifier"),
        config,
    )


def model_artifact_stem(config):
    """Stable filesystem-safe name for one model architecture."""
    return re.sub(
        r"[^A-Za-z0-9]+", "-", str(config.ChooseModeMl)
    ).strip("-")


def model_artifact_paths(root_directory, config):
    directory = Path(root_directory) / "keras_models"
    stem = model_artifact_stem(config)
    return {
        "directory": directory,
        "keras": directory / f"{stem}.keras",
        "h5": directory / f"{stem}.h5",
        "best": directory / f"{stem}__best.keras",
        # Legacy ResFast64 exports were commonly named SAMPLES.h5.
        "legacy_h5": Path(root_directory) / "SAMPLES.h5",
    }


def find_saved_model_artifact(root_directory, config):
    """Find the existing model for an architecture, independent of initialization."""
    paths = model_artifact_paths(root_directory, config)
    explicit_weights = str(getattr(config, "WeightSource", "") or "").strip()
    if explicit_weights and str(config.ChooseModeMl).strip().lower() in {"modelbeans", "resfast64"}:
        candidate = Path(explicit_weights).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Selected ModelBEANS weights file not found: {candidate}")
    if paths["keras"].is_file():
        return paths["keras"]

    # ModelBEANS is intentionally able to continue training directly from
    # the original C# TensorFlow/Keras file supplied by the user. Keep this
    # fallback before generic legacy names so SAMPLES.h5 is never ignored.
    if str(config.ChooseModeMl).strip().lower() in {"modelbeans", "resfast64"}:
        legacy_candidates = (
            paths["legacy_h5"],
            paths["directory"] / "SAMPLES.h5",
            paths["directory"] / "ModelBEANS.h5",
        )
        for candidate in legacy_candidates:
            if candidate.is_file():
                return candidate

    # Compatibility with the short-lived format that incorrectly included
    # initialization in the filename. Prefer the newest trained variant.
    architecture = model_artifact_stem(config)
    legacy_variants = list(
        paths["directory"].glob(f"{architecture}__*.keras")
    )
    legacy_variants = [
        path
        for path in legacy_variants
        if not path.stem.endswith("__best")
    ]
    if legacy_variants:
        return max(legacy_variants, key=lambda path: path.stat().st_mtime)

    legacy_root_model = Path(root_directory) / "model.keras"
    return legacy_root_model if legacy_root_model.is_file() else None


def export_selected_model_to_onnx(root_directory, config):
    """Replace the single runtime model.onnx from the selected Keras model."""
    root = Path(root_directory)
    paths = model_artifact_paths(root_directory, config)
    # WeightSource is an import-only file and may contain weights without a
    # Keras model config. ONNX export must use the newly saved full model.
    source_path = paths["keras"] if paths["keras"].is_file() else None
    if source_path is None:
        export_config = copy.copy(config)
        export_config.WeightSource = ""
        source_path = find_saved_model_artifact(root_directory, export_config)
    if source_path is None:
        raise FileNotFoundError(
            f"Trained Keras model not found: {paths['keras'].name}"
        )
    _convert_to_onnx(str(source_path), config.Device)
    generated_path = paths["directory"] / "model.onnx"
    runtime_path = root / "model.onnx"
    if generated_path != runtime_path and generated_path.is_file():
        os.replace(generated_path, runtime_path)
    if not runtime_path.is_file():
        raise RuntimeError("ONNX converter did not create model.onnx.")
    return str(runtime_path)


def _convert_to_onnx(model_path, device):
    # Loading tf2onnx/onnx during Qt startup can cause a Windows DLL conflict.
    # Import the converter only when an export is actually requested.
    import konvertToOnix

    return konvertToOnix.load_and_convert_model(model_path, device)


def _load_legacy_h5_weights(model, path):
    """Load old Keras 2.5 weights whose H5 has no input-layer group."""
    import h5py
    loaded = 0
    with h5py.File(path, "r") as handle:
        names = handle.attrs.get("layer_names", [])
        source_layers = []
        for raw_name in names:
            name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
            group = handle.get(name)
            if group is None:
                source_layers.append(None)
                continue
            datasets = []
            weight_names = group.attrs.get("weight_names", [])
            if len(weight_names):
                # Keras stores HDF5 members alphabetically in some versions,
                # but records the real kernel/bias order in weight_names.
                for raw_weight_name in weight_names:
                    weight_name = (
                        raw_weight_name.decode()
                        if isinstance(raw_weight_name, bytes)
                        else str(raw_weight_name)
                    )
                    dataset = handle.get(weight_name)
                    if dataset is None:
                        # Older Keras files nest each dataset once more under
                        # the layer group (for example conv2d/conv2d/kernel:0).
                        dataset = group.get(weight_name.rsplit("/", 1)[-1])
                    if dataset is None:
                        dataset = group.get(
                            f"{name}/{weight_name.rsplit('/', 1)[-1]}"
                        )
                    if dataset is not None:
                        datasets.append(dataset)
            else:
                def collect(node):
                    for value in node.values():
                        if isinstance(value, h5py.Dataset):
                            datasets.append(value)
                        elif isinstance(value, h5py.Group):
                            collect(value)
                collect(group)
            source_layers.append([dataset[()] for dataset in datasets])
        source_by_name = {}
        for raw_name, values in zip(names, source_layers):
            name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
            if values is not None:
                source_by_name[name] = values
        used = set()
        # First use exact legacy layer names. This preserves every trained
        # tensor when the old model used the same generated Keras name.
        for layer in model.layers:
            values = source_by_name.get(layer.name)
            if values is None or not layer.weights:
                continue
            if len(values) == len(layer.weights) and all(
                tuple(value.shape) == tuple(weight.shape)
                for value, weight in zip(values, layer.weights)
            ):
                layer.set_weights(values)
                loaded += len(values)
                used.add(layer.name)
        # Some old C# saves have gaps in generated layer names. Fill only
        # still-unmatched layers by the original H5 order and exact shapes.
        target_layers = [layer for layer in model.layers if layer.weights and layer.name not in used]
        remaining = [values for name, values in source_by_name.items() if name not in used]
        for values, layer in zip(remaining, target_layers):
            if len(values) == len(layer.weights) and all(
                tuple(value.shape) == tuple(weight.shape)
                for value, weight in zip(values, layer.weights)
            ):
                layer.set_weights(values)
                loaded += len(values)
    if loaded == 0:
        raise ValueError(f"No compatible weights found in legacy H5: {path}")
    return loaded


def ModelBEANS(num_classes, config):
    """Python equivalent of the C# ``ResNet64`` model used by SAMPLES.h5."""
    channels = 3 if config.Colour == "RGB" else 1
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels), name="img"
    )
    x = layers.Rescaling(1.0 / 255)(inputs)
    x1 = layers.Conv2D(64, (6, 6), strides=(2, 2), padding="same", activation="relu", name="conv2d")(x)
    x1 = layers.BatchNormalization(name="batch_normalization")(x1)
    x2 = layers.Conv2D(64, (2, 2), strides=(2, 2), padding="same", activation="relu", name="conv2d_1")(x)
    x2 = layers.BatchNormalization(name="batch_normalization_1")(x2)
    x = layers.Add(name="add")([x1, x2])
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same", name="max_pooling2d")(x)

    def residual_block(value, filters, conv_name, bn_name, add_name, projection_name=None):
        shortcut = value
        if projection_name is not None:
            shortcut = layers.Conv2D(
                filters, (1, 1), padding="same", activation="relu",
                name=projection_name,
            )(shortcut)
        branch_input = shortcut
        branch = layers.Conv2D(
            filters, (3, 3), padding="same", activation="relu", name=conv_name
        )(branch_input)
        branch = layers.BatchNormalization(name=bn_name)(branch)
        return layers.Add(name=add_name)([shortcut, branch])

    x = residual_block(x, 64, "conv2d_5", "batch_normalization_5", "add_1")
    x = residual_block(x, 128, "conv2d_10", "batch_normalization_9", "add_2", "conv2d_8")
    x = residual_block(x, 128, "conv2d_14", "batch_normalization_13", "add_3")
    x = residual_block(x, 128, "conv2d_18", "batch_normalization_17", "add_4")
    x = residual_block(x, 256, "conv2d_23", "batch_normalization_21", "add_5", "conv2d_21")
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    x = layers.Activation("linear", name="features")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="dense_1")(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name="ModelBEANS"), config,
        # The legacy C# model used Adam with default settings.
        learning_rate=config.LearningRate,
    )


def _resnet18_basic_block(
    x,
    filters,
    stride,
    name,
    regularizer,
):
    shortcut = x
    x = layers.Conv2D(
        filters,
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_conv_1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn_1")(x)
    x = layers.Activation("relu", name=f"{name}_relu_1")(x)
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_conv_2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn_2")(x)
    if stride != 1 or int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(
            filters,
            1,
            strides=stride,
            use_bias=False,
            kernel_regularizer=regularizer,
            name=f"{name}_projection",
        )(shortcut)
        shortcut = layers.BatchNormalization(
            name=f"{name}_projection_bn"
        )(shortcut)
    x = layers.Add(name=f"{name}_add")([shortcut, x])
    return layers.Activation("relu", name=f"{name}_out")(x)


def ModelResNet18(num_classes, config):
    """Canonical ResNet-18 basic-block classifier, trained from scratch."""
    channels = 3 if config.Colour == "RGB" else 1
    regularizer = _regularizer(config)
    inputs = keras.Input(
        shape=(config.ImgDim, config.ImgDim, channels),
        name="image",
    )
    x = layers.Conv2D(
        64,
        7,
        strides=2,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
        name="resnet18_stem_conv",
    )(inputs)
    x = layers.BatchNormalization(name="resnet18_stem_bn")(x)
    x = layers.Activation("relu", name="resnet18_stem_relu")(x)
    x = layers.MaxPooling2D(
        3,
        strides=2,
        padding="same",
        name="resnet18_stem_pool",
    )(x)
    for stage_index, filters in enumerate((64, 128, 256, 512), start=1):
        for block_index in range(1, 3):
            x = _resnet18_basic_block(
                x,
                filters,
                2 if stage_index > 1 and block_index == 1 else 1,
                f"resnet18_stage_{stage_index}_block_{block_index}",
                regularizer,
            )
    x = layers.GlobalAveragePooling2D(name="resnet18_global_pool")(x)
    x = layers.Activation("linear", name="features")(x)
    if config.DropoutRate3 > 0:
        x = layers.Dropout(config.DropoutRate3, name="resnet18_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizer,
        dtype="float16",
        name="classifier",
    )(x)
    return _compile_classifier(
        keras.Model(inputs, outputs, name="resnet18_classifier"),
        config,
    )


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

def backup_previous_training_model(model_directory):
    """Preserve every file needed to resume the previous incompatible model."""
    source_names = (
        "model.keras",
        "model.h5",
        "embedding_model.keras",
        "embedding_model.h5",
        "Labels.txt",
        "Settings.txt",
    )
    existing = [name for name in source_names if os.path.isfile(os.path.join(model_directory, name))]
    if "model.keras" not in existing:
        raise PreviousModelBackupError("Cannot back up previous model: model.keras was not found.")

    backup_root = os.path.join(model_directory, "model_backups")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_directory = os.path.join(backup_root, timestamp)
    try:
        os.makedirs(backup_directory, exist_ok=False)
        for name in existing:
            shutil.copy2(
                os.path.join(model_directory, name),
                os.path.join(backup_directory, name),
            )
    except Exception as exc:
        raise PreviousModelBackupError(
            f"Failed to preserve the previous model; incompatible training was cancelled: {exc}"
        ) from exc

    print(f"{Fore.GREEN}📦 Previous training model preserved: {backup_directory}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}   Files: {', '.join(existing)}{Style.RESET_ALL}")
    return backup_directory


def load_or_create_model(model_directory, ModelInst, num_classes, config, Colour_Model):
        
    #Loads existing model or creates a new one if shape or class mismatch occurs.
   

    model_path = os.path.join(model_directory, "model.keras")

    if os.path.exists(model_path):
        try:
            print(f"{Fore.YELLOW}📥 Attempting to load existing model: {model_path}{Style.RESET_ALL}")
            old_model = tf.keras.models.load_model(model_path)
            with contextlib.redirect_stdout(io.StringIO()):
                expected_model = ModelInst(num_classes, config)

            input_shape_mismatch = (
                old_model.input_shape[1] != config.ImgDim or
                old_model.input_shape[2] != config.ImgDim or
                old_model.input_shape[3] != Colour_Model
            )

            output_shape_mismatch = (
                old_model.output_shape[-1] != num_classes
            )

            structure_mismatch = len(old_model.layers) != len(expected_model.layers)
            if not structure_mismatch:
                for old_layer, expected_layer in zip(old_model.layers, expected_model.layers):
                    old_weights = [tuple(w.shape) for w in old_layer.get_weights()]
                    expected_weights = [tuple(w.shape) for w in expected_layer.get_weights()]
                    if old_layer.__class__.__name__ != expected_layer.__class__.__name__ or old_weights != expected_weights:
                        structure_mismatch = True
                        break

            if input_shape_mismatch or output_shape_mismatch or structure_mismatch:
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

                if structure_mismatch and not input_shape_mismatch and not output_shape_mismatch:
                    print(f"{Fore.RED}Architecture mismatch detected for selected mode '{model_label_by_mode(config)}'.{Style.RESET_ALL}")

                backup_directory = backup_previous_training_model(model_directory)
                new_model = expected_model
                new_model._ml_model_was_recreated = True
                new_model._previous_model_backup_dir = backup_directory
                print(f"{Fore.YELLOW}🔁 Creating a new model for the selected structure. The previous trainable model is safe in model_backups.{Style.RESET_ALL}")
                print_model_info(new_model, "New model for selected structure")
                return new_model

            else:
                print(f"{Fore.GREEN}✅ Model successfully loaded with matching input/output configuration.{Style.RESET_ALL}")
                try:
                    print(f"{Fore.CYAN}🔄 Keeping loaded optimizer state for continued training{Style.RESET_ALL}")
                except Exception as compile_error:
                    print(f"{Fore.YELLOW}⚠️  Could not preserve loaded optimizer state: {compile_error}{Style.RESET_ALL}")
                old_model._ml_model_was_recreated = False
                return old_model

        except PreviousModelBackupError:
            raise
        except Exception as e:
            print(f"{Fore.RED}❌ Failed to load model: {e}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}🔁 Creating a new model from scratch...{Style.RESET_ALL}")
            new_model = ModelInst(num_classes, config)
            new_model._ml_model_was_recreated = True
            print_model_info(new_model, "New model created from scratch")
            return new_model

    else:
        print(f"{Fore.YELLOW}📦 No model file found. Creating new model...{Style.RESET_ALL}")
        new_model = ModelInst(num_classes, config)
        new_model._ml_model_was_recreated = True
        print_model_info(new_model, "New model created")
        return new_model


def build_model_by_mode(num_classes, config):
    mode = str(getattr(config, "ChooseModeMl", "FastCNN")).strip()
    mode_key = mode.lower()
    if mode_key in {"modelbeans", "resfast64"}:
        return ModelBEANS(num_classes, config), "ModelBEANS"
    if mode_key in {"fastcnn", "modelinst1", "fast", "швидка"}:
        model = ModelInst1(num_classes, config)
        return model, "Fast"
    if mode_key in {"balancedcnn", "modelinst", "balanced", "normal", "збалансована"}:
        model = ModelInst(num_classes, config)
        return model, "Balanced"
    if mode_key in {"complexcnn", "resnet50", "complex", "складна"}:
        model = ModelComplex(num_classes, config)
        return model, "Complex"
    if mode_key in {
        "mobilenetv4",
        "mobilenetv4-conv-small",
        "mobilenetv4_conv_small",
        "mobilenet-v4",
    }:
        return ModelMobileNetV4(num_classes, config), "MobileNetV4"
    if mode_key in {"convnext-atto", "convnext_atto", "convnextatto"}:
        return ModelConvNeXtAtto(num_classes, config), "ConvNeXt-Atto"
    if mode_key in {
        "efficientnetb0",
        "efficientnet-b0",
        "efficientnet_b0",
        "efficientnet",
        "factory",
    }:
        model = ModelEfficientNetB0(num_classes, config)
        return model, "EfficientNet-B0"
    if mode_key in {"resnet18", "resnet-18", "resnet_18"}:
        return ModelResNet18(num_classes, config), "ResNet18"
    model = ModelInst(num_classes, config)
    return model, "Balanced"


def model_factory_by_mode(config):
    mode = str(getattr(config, "ChooseModeMl", "FastCNN")).strip().lower()
    if mode in {"modelbeans", "resfast64"}:
        return ModelBEANS
    if mode in {"fastcnn", "modelinst1", "fast", "швидка"}:
        return ModelInst1
    if mode in {"complexcnn", "resnet50", "complex", "складна"}:
        return ModelComplex
    if mode in {
        "mobilenetv4",
        "mobilenetv4-conv-small",
        "mobilenetv4_conv_small",
        "mobilenet-v4",
    }:
        return ModelMobileNetV4
    if mode in {"convnext-atto", "convnext_atto", "convnextatto"}:
        return ModelConvNeXtAtto
    if mode in {
        "efficientnetb0",
        "efficientnet-b0",
        "efficientnet_b0",
        "efficientnet",
        "factory",
    }:
        return ModelEfficientNetB0
    if mode in {"resnet18", "resnet-18", "resnet_18"}:
        return ModelResNet18
    return ModelInst


def model_label_by_mode(config):
    mode = str(getattr(config, "ChooseModeMl", "FastCNN")).strip().lower()
    if mode in {"modelbeans", "resfast64"}:
        return "ModelBEANS"
    if mode in {"fastcnn", "modelinst1", "fast", "швидка"}:
        return "Quick"
    if mode in {"balancedcnn", "modelinst", "balanced", "normal", "збалансована"}:
        return "Balanced"
    if mode in {"complexcnn", "resnet50", "complex", "складна"}:
        return "Complex"
    if mode in {
        "mobilenetv4",
        "mobilenetv4-conv-small",
        "mobilenetv4_conv_small",
        "mobilenet-v4",
    }:
        return "MobileNetV4"
    if mode in {"convnext-atto", "convnext_atto", "convnextatto"}:
        return "ConvNeXt-Atto"
    if mode in {
        "efficientnetb0",
        "efficientnet-b0",
        "efficientnet_b0",
        "efficientnet",
        "factory",
    }:
        return "EfficientNet-B0"
    if mode in {"resnet18", "resnet-18", "resnet_18"}:
        return "ResNet18"
    return "Balanced"


def print_model_info(model, title):
    """Print detailed model information"""
    print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}📋 {title.upper()}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    
    print(f"{Fore.YELLOW}🏗️  Model architecture:{Style.RESET_ALL}")
    print(f"   📥 Input:  {model.input_shape}")
    print(f"   📤 Output: {model.output_shape}")
    print(f"   ⚙️  Params: {model.count_params():,}")
    print(f"   🏷️  Number of classes: {model.output_shape[-1]}")
    
    print(f"\n{Fore.YELLOW}🧠 Configuration:{Style.RESET_ALL}")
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
    print(f"{Fore.CYAN}🎯 TRAINING SUMMARY AFTER {total_epochs} EPOCHS{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.MAGENTA}{'Training Metrics':<25}{Style.RESET_ALL}---  {Fore.GREEN}Loss: {final_train_loss:.4f}{Style.RESET_ALL}   {Fore.GREEN}Accuracy: {final_train_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.MAGENTA}{'Validation Metrics':<25}{Style.RESET_ALL}---  {Fore.BLUE}Loss: {final_val_loss:.4f}{Style.RESET_ALL}   {Fore.BLUE}Accuracy: {final_val_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")
    print(f"\n{Fore.CYAN}{'='*50}")
    print(f"{Fore.GREEN}{'📊 FINAL TRAINING SUMMARY':^50}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*50}")
    print(f"{Fore.MAGENTA}{'Training Metrics':<25}{Style.RESET_ALL}---  {Fore.GREEN}Loss: {final_train_loss:.4f}{Style.RESET_ALL}   {Fore.GREEN}Accuracy: {final_train_accuracy:.2%}{Style.RESET_ALL}  ---")
    print(f"{Fore.MAGENTA}{'Validation Metrics':<25}{Style.RESET_ALL}---  {Fore.BLUE}Loss: {final_val_loss:.4f}{Style.RESET_ALL}  {Fore.BLUE}Accuracy: {final_val_accuracy:.2%}{Style.RESET_ALL}  ---")
  

    
    # Train accuracy is measured on data the model has already seen, therefore
    # averaging it with validation accuracy inflates the reported quality.
    overall_accuracy = final_val_accuracy
    print(f"\n{Fore.CYAN}{'Saved Validation Accuracy:':<25}{Fore.YELLOW}{overall_accuracy:.2%}{Style.RESET_ALL}")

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




def _legacy_Fit(root_directory, config, callbacks=None):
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
            
            print(f"{Fore.GREEN}✅ Efficient loading completed:{Style.RESET_ALL}")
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
    # Ensure embedding_model exists in all code paths (may be created later)
    embedding_model = None
    
    # Create model
    if config.UseMetricLearning:
        print(f"{Fore.CYAN}🎯 Using Metric Learning ({config.MetricLearningType})...{Style.RESET_ALL}")
        
        # Спочатку перевіряємо, чи існує збережена модель
        model_path = os.path.join(model_directory, "model.keras")
        embedding_model_path = os.path.join(model_directory, "embedding_model.keras")
        
        if os.path.exists(model_path) and os.path.exists(embedding_model_path):
            try:
                print(f"{Fore.YELLOW}📥 Loading existing Metric Learning model...{Style.RESET_ALL}")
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
                    print(f"{Fore.GREEN}✅ Metric Learning model successfully loaded!{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}  📊 Classifier model: {model.input_shape} -> {model.output_shape}{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}  🧠 Embedding model: {embedding_model.input_shape} -> {embedding_model.output_shape}{Style.RESET_ALL}")
                    model._ml_model_was_recreated = False
                    
                    # Повторно компілюємо модель з поточними параметрами
                    model.compile(
                        optimizer=keras.optimizers.Adam(learning_rate=config.LearningRate),
                        loss='sparse_categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    
                else:
                    print(f"{Fore.YELLOW}⚠️  Model architecture incompatible, creating a new one...{Style.RESET_ALL}")
                    if not input_compatible:
                        print(f"{Fore.RED}  Input shape: expected {expected_input_shape}, found {model.input_shape}{Style.RESET_ALL}")
                    if not output_compatible:
                        print(f"{Fore.RED}  Output shape: expected {expected_output_shape}, found {model.output_shape}{Style.RESET_ALL}")
                    if not embedding_compatible:
                        print(f"{Fore.RED}  Embedding shape: expected {expected_embedding_shape}, found {embedding_model.output_shape}{Style.RESET_ALL}")
                    raise ValueError("Architecture incompatible")
                    
            except Exception as e:
                print(f"{Fore.YELLOW}⚠️  Failed to load existing model: {e}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}🏗️  Creating new Metric Learning model...{Style.RESET_ALL}")
                model = None
                embedding_model = None
        else:
            print(f"{Fore.CYAN}🏗️  Creating new Metric Learning architecture...{Style.RESET_ALL}")
            model = None
            embedding_model = None
        
        # If model did not load, create a new one
        if model is None or (config.UseMetricLearning and embedding_model is None):
            # Prepare data for Metric Learning
            print(f"{Fore.CYAN}📊 Preparing data for Metric Learning...{Style.RESET_ALL}")
            
            # Отримуємо зображення та мітки з датасету
            all_images = []
            all_labels = []
            
            # Convert tf.data.Dataset to numpy arrays
            print(f"{Fore.YELLOW}🔄 Converting dataset...{Style.RESET_ALL}")
            for batch_images, batch_labels in train_dataset.unbatch().batch(500):  # Великі батчі для швидкості
                all_images.append(batch_images.numpy())
                all_labels.append(batch_labels.numpy())
            
            images_array = np.concatenate(all_images, axis=0)
            labels_array = np.concatenate(all_labels, axis=0)
            
            print(f"{Fore.GREEN}✅ Data prepared: {images_array.shape}, classes: {len(np.unique(labels_array))}{Style.RESET_ALL}")
            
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
            
            print(f"{Fore.YELLOW}⚠️  WARNING: Metric Learning disabled. Using standard classification.{Style.RESET_ALL}")
            model_factory = model_factory_by_mode(config)
            model = load_or_create_model(model_directory, model_factory, num_classes, config, Colour_Model)
            model_label = model_label_by_mode(config)
            embedding_model = None
            print(f"{Fore.CYAN}🏗️  Using {model_label} classification architecture...{Style.RESET_ALL}")
            print(f"{Fore.GREEN}✅ {model_label} model ready: {model.input_shape} -> {model.output_shape}{Style.RESET_ALL}")
            
            # Виводимо детальну архітектуру створеної моделі
            print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
            print(f"{Fore.MAGENTA}📋 {model_label.upper()} MODEL ARCHITECTURE{Style.RESET_ALL}")
            print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
            
            print(f"{Fore.YELLOW}🏗️  Main model (Classifier):{Style.RESET_ALL}")
            print(f"   📥 Input:  {model.input_shape}")
            print(f"   📤 Output: {model.output_shape}")
            print(f"   ⚙️  Params: {model.count_params():,}")
            
            if embedding_model:
                print(f"\n{Fore.YELLOW}🧠 Backbone model (Embeddings):{Style.RESET_ALL}")
                print(f"   📥 Input:  {embedding_model.input_shape}")
                print(f"   📤 Output: {embedding_model.output_shape}")
                print(f"   ⚙️  Params: {embedding_model.count_params():,}")
            
            print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")
        
        elif config.UseMetricLearning:
            # A compatible model was loaded above. Keep that exact instance so
            # training continues from its weights instead of silently starting
            # again with a newly built model.
            model_label = model_label_by_mode(config)
            print(f"{Fore.CYAN}🏗️  Continuing training with loaded {model_label} classification model...{Style.RESET_ALL}")
        
            # Create embedding model from intermediate layer for analysis
            print(f"{Fore.YELLOW}🧠 Creating embedding model for analysis...{Style.RESET_ALL}")
        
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
                print(f"{Fore.GREEN}✅ Embedding model created from layer '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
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
                    print(f"{Fore.GREEN}✅ Embedding model created from layer '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
                    break
            else:
                # Fallback - використовуємо передостанній шар
                embedding_model = keras.Model(
                    inputs=model.input, 
                    outputs=model.layers[-2].output,
                    name="feature_extractor"
                )
                print(f"{Fore.YELLOW}⚠️  Using penultimate layer '{model.layers[-2].name}': {embedding_model.output_shape}{Style.RESET_ALL}")



    # If for any reason model wasn't created above (e.g. UseMetricLearning == False),
    # create a standard classification model so `model` is always defined before training.
    if 'model' not in locals() or model is None:
        model_factory = model_factory_by_mode(config)
        model_label = model_label_by_mode(config)
        print(f"{Fore.CYAN}🏗️  Loading or creating {model_label} classification model...{Style.RESET_ALL}")
        model = load_or_create_model(model_directory, model_factory, num_classes, config, Colour_Model)

        # Attempt to build an embedding model (feature extractor) from an intermediate layer
        embedding_model = None
        for i, layer in enumerate(reversed(model.layers)):
            try:
                name_lower = layer.name.lower()
            except Exception:
                name_lower = ''
            if 'dense' in name_lower and layer.output_shape[-1] != num_classes:
                embedding_layer_index = len(model.layers) - i - 1
                embedding_model = keras.Model(
                    inputs=model.input,
                    outputs=model.layers[embedding_layer_index].output,
                    name="feature_extractor"
                )
                print(f"{Fore.GREEN}✅ Embedding model created from layer '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
                break
        else:
            for i, layer in enumerate(reversed(model.layers)):
                try:
                    name_lower = layer.name.lower()
                except Exception:
                    name_lower = ''
                if 'global_average_pooling' in name_lower or 'flatten' in name_lower:
                    embedding_layer_index = len(model.layers) - i - 1
                    embedding_model = keras.Model(
                        inputs=model.input,
                        outputs=model.layers[embedding_layer_index].output,
                        name="feature_extractor"
                    )
                    print(f"{Fore.GREEN}✅ Embedding model created from layer '{model.layers[embedding_layer_index].name}': {embedding_model.output_shape}{Style.RESET_ALL}")
                    break
            else:
                # Final fallback - use penultimate layer
                if len(model.layers) >= 2:
                    embedding_model = keras.Model(
                        inputs=model.input,
                        outputs=model.layers[-2].output,
                        name="feature_extractor"
                    )
                    print(f"{Fore.YELLOW}⚠️  Using penultimate layer '{model.layers[-2].name}': {embedding_model.output_shape}{Style.RESET_ALL}")

    # === НАЛАШТУВАННЯ CALLBACKS ===
    print(f"\n{Fore.CYAN}🔧 Setting up callbacks for training...{Style.RESET_ALL}")
    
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
            self.last_epoch_logs = {}
            
        def on_epoch_end(self, epoch, logs=None):
            self.completed_epochs = epoch + 1
            self.last_epoch_logs = dict(logs or {})
            
            # Отримуємо метрики
            train_loss = self.last_epoch_logs.get('loss', 0)
            train_accuracy = self.last_epoch_logs.get('accuracy', 0)
            val_loss = self.last_epoch_logs.get('val_loss', 0)
            val_accuracy = self.last_epoch_logs.get('val_accuracy', 0)
            
            # Виводимо прогрес
            print_training_progress(self.completed_epochs, config.Epoh, train_loss, train_accuracy, val_loss, val_accuracy)
            
        def on_train_end(self, logs=None):
            # Вивід підсумку після завершення навчання
            # Keras usually does not pass epoch metrics to on_train_end, so use the
            # last completed epoch. Otherwise Overall Model Accuracy becomes wrong.
            final_logs = self.last_epoch_logs or {}
            final_train_loss = final_logs.get('loss', 0)
            final_train_accuracy = final_logs.get('accuracy', 0)
            final_val_loss = final_logs.get('val_loss', 0)
            final_val_accuracy = final_logs.get('val_accuracy', 0)
            
            print_final_summary(self.completed_epochs, final_train_loss, final_train_accuracy, final_val_loss, final_val_accuracy)
            
            # Зберігаємо лише validation accuracy. Train accuracy не є незалежною
            # перевіркою і не повинна підвищувати підсумковий показник.
            overall_accuracy = final_val_accuracy
            
            # Оновлення Settings.txt
            settings_file_path = os.path.join(root_directory, 'Settings.txt')
            update_settings_file(settings_file_path, overall_accuracy)
    
    # Створюємо контрольний callback
    control_callback = TrainingControlCallback(model_directory, embedding_model)
    
    # Список всіх callbacks
    callbacks_list = [
        checkpoint_callback,
        reduce_lr_callback,
        control_callback
    ]
    if callbacks:
        callbacks_list = list(callbacks_list) + list(callbacks)
    
    print(f"{Fore.GREEN}✅ Callbacks configured:{Style.RESET_ALL}")
    print(f"   📊 ModelCheckpoint: saving best model ({config.MonitorMetric})")
    print("   ⏱️  Automatic early stopping: disabled")
    print(f"   📉 ReduceLR: decrease LR by factor {config.ReduceLRFactor} after {config.ReduceLRPatience} epochs")
    print(f"   🎯 Monitor: {config.MonitorMetric}")

    # === НАВЧАННЯ МОДЕЛІ ===
    try:
        print(f"\n{Fore.CYAN}🎯 Starting training with callbacks (Ctrl+C to abort)...{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}⚙️  Training parameters:{Style.RESET_ALL}")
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
            
            # Check how many epochs completed
            completed_epochs = len(history.history.get('loss', []))
            print(f"\n{Fore.GREEN}✅ Training completed after {completed_epochs} epochs{Style.RESET_ALL}")
            
        except KeyboardInterrupt:
            print(f"\n{Fore.YELLOW}⚠️  Training interrupted by user!{Style.RESET_ALL}")
            print(f"{Fore.CYAN}💾 Performing emergency save...{Style.RESET_ALL}")
            
            # Аварійне збереження поточної моделі
            try:
                # Збереження основної моделі
                emergency_model_path = os.path.join(model_directory, f"emergency_save_interrupted.keras")
                model.save(emergency_model_path)
                print(f"{Fore.GREEN}✅ Emergency model saved: {emergency_model_path}{Style.RESET_ALL}")
                
                # Збереження стандартних файлів
                standard_model_path = os.path.join(model_directory, "model.keras")
                standard_model_h5_path = os.path.join(model_directory, "model.h5")
                model.save(standard_model_path)
                model.save(standard_model_h5_path)
                print(f"{Fore.GREEN}✅ Standard model files updated{Style.RESET_ALL}")
                
                # Збереження embedding моделі якщо є
                if embedding_model is not None:
                    embedding_emergency_path = os.path.join(model_directory, "embedding_emergency_save.keras")
                    embedding_model.save(embedding_emergency_path)
                    
                    embedding_standard_path = os.path.join(model_directory, "embedding_model.keras")
                    embedding_standard_h5_path = os.path.join(model_directory, "embedding_model.h5")
                    embedding_model.save(embedding_standard_path)
                    embedding_model.save(embedding_standard_h5_path)
                    print(f"{Fore.GREEN}✅ Embedding model saved{Style.RESET_ALL}")
                    
            except Exception as save_error:
                print(f"{Fore.RED}❌ Error during emergency save: {save_error}{Style.RESET_ALL}")
            
            # Повертаємо модель
            return history





    except Exception as e:
        raise RuntimeError(f"Error during training: {e}")

    # Збереження моделі у форматі TensorFlow SavedModel
    PachModel = os.path.join(model_directory, "model.keras")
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
        labels_to_save = list(dict.fromkeys(Labels))
        with open(data_file_path, 'w') as file:
            for label in labels_to_save:
                file.write(label + '\n')  # Кожен елемент у новому рядку

        print(f"{Fore.CYAN}🧾 Labels file saved to:{Style.RESET_ALL}")
        print(f"{Fore.GREEN} └── {data_file_path}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}❌ ERROR saving labels to: {data_file_path}{Style.RESET_ALL}")
        raise RuntimeError(f"{Fore.RED}🔥 Save Labels failed: {e}{Style.RESET_ALL}")
        

    onnx_path = os.path.join(model_directory, "model.onnx")
    # Preserve the previous ONNX only when the architecture really changed.
    # Continued training with unchanged parameters updates model.onnx in place.
    if os.path.exists(onnx_path) and getattr(model, "_ml_model_was_recreated", False):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_onnx_path = os.path.join(model_directory, f"model_{timestamp}.onnx")
        try:
            os.replace(onnx_path, backup_onnx_path)
            print(f"{Fore.YELLOW}📦 Previous ONNX renamed to: {backup_onnx_path}{Style.RESET_ALL}")
        except Exception as backup_error:
            print(f"{Fore.YELLOW}⚠️ Could not rename previous ONNX: {backup_error}{Style.RESET_ALL}")
    _convert_to_onnx(PachModel, config.Device)
    
    # Аналіз embeddings та генерація графіків (для всіх типів моделей)
    if embedding_model is not None:
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        if config.UseMetricLearning:
            print(f"{Fore.GREEN}🎯 METRIC LEARNING ANALYSIS{Style.RESET_ALL}")
        else:
            print(f"{Fore.GREEN}📊 FEATURE ANALYSIS & VISUALIZATION{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        try:
            # Створюємо аналізатор
            from embedding_analyzer import EmbeddingAnalyzer
            
            # Передаємо назви класів до аналізатора
            class_names = Labels  # Використовуємо справжні назви класів
            analyzer = EmbeddingAnalyzer(embedding_model, class_names=class_names)
            
            # If images_array is not defined (when loading an existing model), get data from the dataset
            if 'images_array' not in locals():
                print(f"{Fore.YELLOW}📥 Loading data for analysis from dataset...{Style.RESET_ALL}")
                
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
                
                print(f"{Fore.GREEN}✅ Loaded {images_array.shape[0]} images for analysis{Style.RESET_ALL}")
            
            # Беремо частину даних для аналізу
            analysis_size = min(200, len(images_array))
            analysis_images = images_array[:analysis_size]
            analysis_labels = labels_array[:analysis_size]
            
            print(f"{Fore.CYAN}📊 Computing embeddings for {analysis_size} images...{Style.RESET_ALL}")
            embeddings = analyzer.compute_embeddings(analysis_images, analysis_labels)
            
            # Аналіз розподілу
            print(f"{Fore.CYAN}📈 Analyzing embedding distribution...{Style.RESET_ALL}")
            distribution_stats = analyzer.analyze_embedding_distribution()
            
            # Аналіз центрів класів з назвами
            print(f"{Fore.CYAN}🎯 Analyzing class centers...{Style.RESET_ALL}")
            centers, class_stats, inter_distances = analyzer.compute_class_centers()
            
            # Виводимо статистики з назвами класів
            print(f"\n{Fore.YELLOW}📊 Class statistics:{Style.RESET_ALL}")
            for class_idx in sorted(class_stats.keys()):
                class_name = class_names[int(class_idx)] if int(class_idx) < len(class_names) else f"Class_{int(class_idx)}"
                stats = class_stats[class_idx]
                print(f"{Fore.GREEN}  📋 {class_name} (Class {int(class_idx)}):{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Count: {stats['count']}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Mean intra-distance: {stats['mean_intra_distance']:.4f}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}    Std intra-distance: {stats['std_intra_distance']:.4f}{Style.RESET_ALL}")
            
            # Міжкласові відстані з назвами
            print(f"\n{Fore.YELLOW}📏 Inter-class distances:{Style.RESET_ALL}")
            for (class1, class2), distance in inter_distances.items():
                name1 = class_names[int(class1)] if int(class1) < len(class_names) else f"Class_{int(class1)}"
                name2 = class_names[int(class2)] if int(class2) < len(class_names) else f"Class_{int(class2)}"
                print(f"{Fore.CYAN}  {name1} ↔ {name2}: {distance:.4f}{Style.RESET_ALL}")
            
            # Якість кластеризації
            print(f"{Fore.CYAN}🔍 Evaluating clustering quality...{Style.RESET_ALL}")
            clustering_metrics = analyzer.analyze_clustering_quality()
            
            # Створюємо heatmap подібності з назвами класів
            print(f"{Fore.CYAN}🔥 Creating similarity heatmap with class names...{Style.RESET_ALL}")
            analyzer.create_similarity_heatmap(
                max_samples=min(100, analysis_size)
            )
            
            # Створюємо звіт з назвами класів
            print(f"{Fore.CYAN}📋 Generating comprehensive report with class names...{Style.RESET_ALL}")
            if config.UseMetricLearning:
                report_dir = os.path.join(model_directory, "metric_learning_analysis")
            else:
                report_dir = os.path.join(model_directory, "feature_analysis")
            analyzer.generate_comprehensive_report(report_dir)
            try:
                summary_path = os.path.join(report_dir, "summary.txt")
                with open(summary_path, "a", encoding="utf-8") as summary_file:
                    summary_file.write("\nQuality metrics\n")
                    for metric_name, metric_value in clustering_metrics.items():
                        summary_file.write(f"{metric_name}: {metric_value:.6f}\n")
            except Exception as summary_error:
                print(f"{Fore.YELLOW}⚠️ Could not append quality metrics to summary: {summary_error}{Style.RESET_ALL}")
            analyzer.cleanup_root_duplicates(model_directory)
            
            # Виводимо ключові метрики
            print(f"\n{Fore.YELLOW}📊 KEY METRICS:{Style.RESET_ALL}")
            if config.UseMetricLearning:
                print(f"{Fore.GREEN}  ✨ Embedding dimension: {config.EmbeddingDim}{Style.RESET_ALL}")
            else:
                print(f"{Fore.GREEN}  ✨ Feature dimension: {embedding_model.output_shape[-1]}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}  ✨ Number of classes: {len(np.unique(analysis_labels))}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}  ✨ Class names: {', '.join(class_names[:5])}{'...' if len(class_names) > 5 else ''}{Style.RESET_ALL}")
            if 'silhouette_true_labels' in clustering_metrics:
                print(f"{Fore.GREEN}  ✨ Silhouette Score: {clustering_metrics['silhouette_true_labels']:.4f}{Style.RESET_ALL}")
            if 'adjusted_rand_index' in clustering_metrics:
                print(f"{Fore.GREEN}  ✨ Adjusted Rand Index: {clustering_metrics['adjusted_rand_index']:.4f}{Style.RESET_ALL}")
            
            print(f"\n{Fore.CYAN}📁 CREATED ANALYSIS FILES:{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  🖼️  feature_analysis/embedding_distribution.png - feature distribution{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}  🔥 feature_analysis/similarity_heatmap.png - similarity matrix with class names{Style.RESET_ALL}")
            if config.UseMetricLearning:
                print(f"{Fore.YELLOW}  📁 metric_learning_analysis/ - full report with class names{Style.RESET_ALL}")
            else:
                print(f"{Fore.YELLOW}  📁 feature_analysis/ - full feature analysis report{Style.RESET_ALL}")
            
        except Exception as e:
            if config.UseMetricLearning:
                print(f"{Fore.RED}❌ Error during Metric Learning analysis: {e}{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}❌ Error during feature analysis: {e}{Style.RESET_ALL}")
            import traceback
            traceback.print_exc()
        finally:
            analyzer = None
            embedding_model = None
            release_tensorflow_resources()
    else:
        model = None
        embedding_model = None
        release_tensorflow_resources()

    return history


def _models_are_compatible(loaded_model, expected_model):
    """Compare executable structure without unstable generated layer names."""
    try:
        if tuple(loaded_model.input_shape) != tuple(expected_model.input_shape):
            return False
        if tuple(loaded_model.output_shape) != tuple(expected_model.output_shape):
            return False
        loaded_layer_types = tuple(
            layer.__class__.__name__ for layer in loaded_model.layers
        )
        expected_layer_types = tuple(
            layer.__class__.__name__ for layer in expected_model.layers
        )
        if loaded_layer_types != expected_layer_types:
            return False
        loaded_weights = tuple(tuple(weight.shape) for weight in loaded_model.weights)
        expected_weights = tuple(
            tuple(weight.shape) for weight in expected_model.weights
        )
        return loaded_weights == expected_weights
    except Exception:
        return False


def _write_professional_settings(
    root_directory,
    config,
    data,
    report,
    run_directory,
):
    snapshot = professional_training.config_snapshot(config)
    lines = [
        "ML MicrOptik training summary",
        f"RunDirectory: {run_directory}",
        f"DatasetSHA256: {data.dataset_hash}",
        f"TrainSamples: {len(data.train_records)}",
        f"ValidationSamples: {len(data.validation_records)}",
        f"TestSamples: {len(data.test_records)}",
        f"TestAccuracy: {report['accuracy']:.6f}",
        f"TestBalancedAccuracy: {report['balanced_accuracy']:.6f}",
        "",
        "Effective configuration:",
    ]
    lines.extend(f"{key}: {value}" for key, value in sorted(snapshot.items()))
    Path(root_directory, "Settings.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def Fit(root_directory, config, callbacks=None):
    """Professional deterministic classification training pipeline."""
    config.validate()
    professional_training.set_reproducibility(config.RandomSeed)
    policy_name = "mixed_float16" if tf.config.list_physical_devices("GPU") else "float32"
    mixed_precision.set_global_policy(policy_name)

    root = Path(root_directory).resolve()
    samples_directory = root / "SAMPLES"
    root.mkdir(parents=True, exist_ok=True)
    run_directory = professional_training.create_run_directory(root, config)
    status_path = run_directory / "status.json"
    status_path.write_text(
        json.dumps({"status": "running"}, indent=2),
        encoding="utf-8",
    )

    try:
        data = professional_training.prepare_data(
            samples_directory, config, run_directory
        )
        global Labels
        Labels = list(data.class_names)
        num_classes = len(Labels)
        print(
            f"{Fore.GREEN}Split ready: train={len(data.train_records)}, "
            f"validation={len(data.validation_records)}, "
            f"test={len(data.test_records)}{Style.RESET_ALL}"
        )
        print(
            f"{Fore.CYAN}SplitMode={config.SplitMode}, "
            f"Seed={config.RandomSeed}, DatasetSHA256={data.dataset_hash}"
            f"{Style.RESET_ALL}"
        )

        model_factory = model_factory_by_mode(config)
        artifact_paths = model_artifact_paths(root, config)
        artifact_paths["directory"].mkdir(parents=True, exist_ok=True)
        model_path = artifact_paths["keras"]
        model = None
        recreated = False
        # Compatibility bridge for installations that predate the single
        # architecture-specific filename.
        load_path = find_saved_model_artifact(root, config)
        if load_path is not None:
            # Initialization describes creation only. Do not download or build
            # ImageNet weights merely to validate an already trained model.
            compatibility_config = copy.copy(config)
            compatibility_config.Initialization = "from_scratch"
            expected_model = model_factory(num_classes, compatibility_config)
            loaded_model = None
            try:
                loaded_model = keras.models.load_model(load_path, compile=True)
            except (ValueError, OSError) as exc:
                # The original ResFast64 often used model.save_weights(),
                # producing SAMPLES.h5 without a model config. It is not a
                # load_model() artifact, but its tensors are compatible with
                # the exact ModelBEANS definition above.
                is_modelbeans = str(config.ChooseModeMl).strip().lower() in {
                    "modelbeans", "resfast64"
                }
                is_legacy_weights = (
                    Path(load_path).name.lower() == "samples.h5"
                    or bool(str(getattr(config, "WeightSource", "") or "").strip())
                )
                if not (is_modelbeans and is_legacy_weights):
                    raise
                _load_legacy_h5_weights(expected_model, load_path)
                model = expected_model
                recreated = False
                _compile_classifier(model, config)
                print(
                    f"{Fore.GREEN}ModelBEANS weights loaded from "
                    f"{load_path.name}; continuing training.{Style.RESET_ALL}"
                )
            if loaded_model is not None and _models_are_compatible(loaded_model, expected_model):
                model = loaded_model
                if getattr(model, "optimizer", None) is None:
                    _compile_classifier(model, config)
                print(
                    f"{Fore.GREEN}Compatible {config.ChooseModeMl} model loaded "
                    f"from {load_path.name}; training continues from existing "
                    f"weights and optimizer state. Initialization is ignored "
                    f"for an existing model.{Style.RESET_ALL}"
                )
            elif model is None:
                recreated = True
                print(
                    f"{Fore.YELLOW}The selected model configuration has no "
                    f"compatible saved weights; a new model will be created."
                    f"{Style.RESET_ALL}"
                )
                expected_model = model_factory(num_classes, config)
        else:
            expected_model = model_factory(num_classes, config)
        if model is None:
            model = expected_model
            recreated = True
        model._ml_model_was_recreated = recreated

        checkpoint_path = run_directory / "best_model.keras"
        callback_list = [
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor=config.MonitorMetric,
                save_best_only=config.SaveBestOnly,
                verbose=1,
                mode="min" if config.MonitorMetric == "val_loss" else "max",
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor=config.MonitorMetric,
                factor=config.ReduceLRFactor,
                patience=config.ReduceLRPatience,
                min_lr=max(config.LearningRate * 0.001, 1e-8),
                verbose=1,
                mode="min" if config.MonitorMetric == "val_loss" else "max",
            ),
            keras.callbacks.CSVLogger(
                str(run_directory / "training_log.csv"), append=True
            ),
        ]
        if callbacks:
            callback_list.extend(callbacks)

        try:
            if (
                recreated
                and config.Initialization == "pretrained_finetune"
                and config.Epoh > 1
            ):
                warmup_epochs = min(5, max(1, config.Epoh // 5))
                warmup_history = model.fit(
                    data.train_dataset,
                    validation_data=data.validation_dataset,
                    epochs=warmup_epochs,
                    callbacks=callback_list,
                    class_weight=data.class_weights,
                    verbose=0,
                )
                model.get_layer("efficientnet_b0_backbone").trainable = True
                _compile_classifier(
                    model, config, max(config.LearningRate * 0.1, 1e-7)
                )
                history = model.fit(
                    data.train_dataset,
                    validation_data=data.validation_dataset,
                    initial_epoch=warmup_epochs,
                    epochs=config.Epoh,
                    callbacks=callback_list,
                    class_weight=data.class_weights,
                    verbose=0,
                )
                for key, values in warmup_history.history.items():
                    history.history[key] = list(values) + list(
                        history.history.get(key, [])
                    )
            else:
                history = model.fit(
                    data.train_dataset,
                    validation_data=data.validation_dataset,
                    epochs=config.Epoh,
                    callbacks=callback_list,
                    class_weight=data.class_weights,
                    verbose=0,
                )
        except tf.errors.ResourceExhaustedError as exc:
            raise RuntimeError(
                f"GPU memory is insufficient for BatchSize={data.effective_batch_size}. "
                "Reduce BatchSize and start training again."
            ) from exc
        manually_stopped = any(
            bool(getattr(callback, "stopped", False))
            for callback in (callbacks or [])
        )
        professional_training.save_history(history, run_directory)

        if checkpoint_path.is_file():
            best_model = keras.models.load_model(checkpoint_path, compile=True)
        else:
            best_model = model
        if getattr(best_model, "optimizer", None) is None:
            _compile_classifier(best_model, config)

        report = professional_training.save_classification_report(
            best_model, data, run_directory, root
        )
        embedding_report = professional_training.save_embedding_analysis(
            best_model, data, run_directory, root
        )
        best_model.save(artifact_paths["keras"])
        best_model.save(artifact_paths["h5"])
        if checkpoint_path.is_file():
            shutil.copy2(checkpoint_path, artifact_paths["best"])
        (root / "Labels.txt").write_text(
            "\n".join(data.class_names) + "\n",
            encoding="utf-8",
        )
        _write_professional_settings(
            root, config, data, report, run_directory
        )

        export_selected_model_to_onnx(root, config)
        professional_training.copy_run_artifacts(
            root,
            run_directory,
            keras_path=artifact_paths["keras"],
            h5_path=artifact_paths["h5"],
        )

        summary = {
            "status": "stopped" if manually_stopped else "completed",
            "run_directory": str(run_directory),
            "dataset_sha256": data.dataset_hash,
            "test_accuracy": report["accuracy"],
            "test_balanced_accuracy": report["balanced_accuracy"],
            "embedding_analysis": embedding_report,
        }
        status_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        history.run_directory = str(run_directory)
        history.model_path = str(artifact_paths["keras"])
        history.classification_report = report
        history.manually_stopped = manually_stopped
        print(
            f"{Fore.GREEN}Independent test: "
            f"accuracy={report['accuracy']:.4f}, "
            f"balanced_accuracy={report['balanced_accuracy']:.4f}"
            f"{Style.RESET_ALL}"
        )
        return history
    except Exception as exc:
        status_path.write_text(
            json.dumps(
                {"status": "failed", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise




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
