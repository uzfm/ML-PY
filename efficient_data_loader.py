import os
import numpy as np
import tensorflow as tf
from PIL import Image
from colorama import Fore, Style
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import random

class EfficientDataGenerator:
    """
    Ефективний генератор даних для великих датасетів.
    Завантажує зображення пакетами, а не все в пам'ять одразу.
    """
    
    def __init__(self, root_directory, config, mode='train'):
        self.root_directory = root_directory
        self.config = config
        self.mode = mode
        
        # Збираємо шляхи до файлів замість завантаження зображень
        self.file_paths, self.labels, self.class_names = self._scan_directory()
        
        # Кодуємо мітки
        self.label_encoder = LabelEncoder()
        self.encoded_labels = self.label_encoder.fit_transform(self.labels)
        
        # Розділяємо на train/val
        self._split_data()
        
        print(f"{Fore.GREEN}✅ Ефективний генератор створений:{Style.RESET_ALL}")
        print(f"   📁 Знайдено {len(self.file_paths)} зображень")
        print(f"   🏷️  Класів: {len(self.class_names)}")
        print(f"   🧠 Train: {len(self.train_paths)} зображень")
        print(f"   ⚡ Validation: {len(self.val_paths)} зображень")
        
    def _scan_directory(self):
        """Сканує директорію та збирає шляхи до файлів"""
        file_paths = []
        labels = []
        class_names = []
        
        max_per_class = self.config.MaxImagesPerClass if self.config.MaxImagesPerClass > 0 else float('inf')
        
        for subdirectory in os.listdir(self.root_directory):
            subdirectory_path = os.path.join(self.root_directory, subdirectory)
            
            if os.path.isdir(subdirectory_path):
                class_names.append(subdirectory)
                class_count = 0
                
                for file in os.listdir(subdirectory_path):
                    if class_count >= max_per_class:
                        break
                        
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        file_path = os.path.join(subdirectory_path, file)
                        file_paths.append(file_path)
                        labels.append(subdirectory)
                        class_count += 1
                
                if max_per_class < float('inf'):
                    total_files = len([f for f in os.listdir(subdirectory_path) 
                                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
                    print(f"   📋 {subdirectory}: {total_files} -> обмежено до {class_count}")
                else:
                    print(f"   📋 {subdirectory}: {class_count} зображень")
        
        return file_paths, labels, class_names
    
    def _split_data(self):
        """Розділяє дані на train/validation"""
        try:
            # Стратифікований розподіл
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                self.file_paths, 
                self.encoded_labels,
                test_size=self.config.ValidSplit,
                random_state=42,
                stratify=self.encoded_labels
            )
        except Exception:
            # Якщо стратифікація не вдається
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                self.file_paths, 
                self.encoded_labels,
                test_size=self.config.ValidSplit,
                random_state=42
            )
        
        self.train_paths = train_paths
        self.val_paths = val_paths
        self.train_labels = train_labels
        self.val_labels = val_labels
    
    def _load_and_preprocess_image(self, file_path):
        """Завантажує та обробляє одне зображення"""
        try:
            if self.config.Colour == 'RGB':
                image = Image.open(file_path).convert('RGB')
            else:
                image = Image.open(file_path).convert('L')
            
            image = image.resize((self.config.ImgDim, self.config.ImgDim))
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Додаємо канал для grayscale
            if self.config.Colour == 'Gray' and len(image_array.shape) == 2:
                image_array = np.expand_dims(image_array, axis=-1)
            
            return image_array
            
        except Exception as e:
            print(f"{Fore.RED}❌ Помилка завантаження {file_path}: {e}{Style.RESET_ALL}")
            # Повертаємо порожнє зображення у випадку помилки
            if self.config.Colour == 'RGB':
                return np.zeros((self.config.ImgDim, self.config.ImgDim, 3), dtype=np.float32)
            else:
                return np.zeros((self.config.ImgDim, self.config.ImgDim, 1), dtype=np.float32)
    
    def create_dataset(self, mode='train', batch_size=None):
        """Створює TensorFlow Dataset з пакетним завантаженням"""
        if batch_size is None:
            batch_size = self.config.BatchSize
            
        if mode == 'train':
            paths = self.train_paths
            labels = self.train_labels
        else:
            paths = self.val_paths  
            labels = self.val_labels
        
        # Створюємо Dataset з шляхів
        path_dataset = tf.data.Dataset.from_tensor_slices(paths)
        label_dataset = tf.data.Dataset.from_tensor_slices(labels)
        dataset = tf.data.Dataset.zip((path_dataset, label_dataset))
        
        # Завантажуємо зображення по одному за допомогою tf.py_function
        def load_image_tf(path, label):
            def load_wrapper(path):
                return self._load_and_preprocess_image(path.numpy().decode('utf-8'))
            
            image = tf.py_function(
                func=load_wrapper,
                inp=[path],
                Tout=tf.float32
            )
            
            # Встановлюємо форму для оптимізації
            if self.config.Colour == 'RGB':
                image.set_shape([self.config.ImgDim, self.config.ImgDim, 3])
            else:
                image.set_shape([self.config.ImgDim, self.config.ImgDim, 1])
            
            return image, label
        
        dataset = dataset.map(load_image_tf, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Аугментація тільки для train
        if mode == 'train':
            dataset = dataset.map(self._augment_image, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Перемішування, пакетування та prefetch
        if mode == 'train':
            dataset = dataset.shuffle(buffer_size=min(1000, len(paths)))
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def _augment_image(self, image, label):
        """Аугментація зображень для train набору"""
        # Дзеркальне відображення
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        
        # Обертання
        image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        
        # Зміна яскравості та контрасту
        image = tf.image.random_brightness(image, max_delta=0.3)
        image = tf.image.random_contrast(image, lower=0.7, upper=1.3)
        
        # Зміна насиченості (тільки для RGB)
        if self.config.Colour == 'RGB':
            image = tf.image.random_saturation(image, lower=0.7, upper=1.3)
        
        # Zoom (випадкове кадрування та масштабування)
        image = tf.image.random_crop(image, 
            size=[int(self.config.ImgDim * 0.8), int(self.config.ImgDim * 0.8), 
                  3 if self.config.Colour == 'RGB' else 1])
        image = tf.image.resize(image, [self.config.ImgDim, self.config.ImgDim])
        
        # Обмежуємо значення пікселів
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image, label
    
    def get_num_classes(self):
        """Повертає кількість класів"""
        return len(self.class_names)
    
    def get_class_names(self):
        """Повертає назви класів"""
        return self.class_names
    
    def get_steps_per_epoch(self, mode='train'):
        """Повертає кількість кроків на епоху"""
        if mode == 'train':
            return len(self.train_paths) // self.config.BatchSize
        else:
            return len(self.val_paths) // self.config.BatchSize


def create_efficient_datasets(root_directory, config):
    """
    Створює ефективні train та validation datasets
    """
    print(f"{Fore.CYAN}🚀 Створення ефективного генератора даних...{Style.RESET_ALL}")
    
    # Створюємо генератор
    generator = EfficientDataGenerator(root_directory, config)
    
    # Створюємо datasets
    train_dataset = generator.create_dataset('train', config.BatchSize)
    val_dataset = generator.create_dataset('val', config.BatchSize)
    
    print(f"{Fore.GREEN}✅ Datasets створені з BatchSize: {config.BatchSize}{Style.RESET_ALL}")
    
    return train_dataset, val_dataset, generator.get_num_classes(), generator.get_class_names()