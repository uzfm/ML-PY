#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Повна реалізація Metric Learning для проекту ML-PY
Включає: Triplet Loss, Contrastive Loss, Center Loss, ArcFace, та інші метрики
Автор: ML-PY Project
Дата: 2025
"""

from colorama import Fore, Style, init
init(autoreset=True)

import tensorflow as tf
import numpy as np
import keras
from keras import layers, models, callbacks
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
import os
from typing import Tuple, List, Optional
import random

# Опціональні імпорти для візуалізації
try:
    from sklearn.manifold import TSNE
    TSNE_AVAILABLE = True
except ImportError:
    TSNE_AVAILABLE = False
    print(f"{Fore.YELLOW}⚠️  TSNE is not available{Style.RESET_ALL}")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print(f"{Fore.YELLOW}⚠️  Matplotlib is not available{Style.RESET_ALL}")

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    print(f"{Fore.YELLOW}⚠️  Seaborn is not available{Style.RESET_ALL}")


class MetricLearningConfig:
    """Конфігурація для Metric Learning"""
    def __init__(self, dictionary=None):
        if dictionary is None:
            dictionary = {}
        
        # Основні параметри
        self.embedding_dim = int(dictionary.get('EmbeddingDim', 128))
        self.margin = float(dictionary.get('Margin', '0.5').replace(',', '.'))
        self.alpha = float(dictionary.get('Alpha', '0.2').replace(',', '.'))
        self.scale = float(dictionary.get('Scale', '30.0').replace(',', '.'))
        
        # Параметри для Center Loss
        self.center_loss_alpha = float(dictionary.get('CenterLossAlpha', '0.5').replace(',', '.'))
        self.center_loss_factor = float(dictionary.get('CenterLossFactor', '0.003').replace(',', '.'))
        
        # Нові параметри регуляризації та навчання
        self.dropout_rate1 = float(dictionary.get('DropoutRate1', '0.4').replace(',', '.'))
        self.dropout_rate2 = float(dictionary.get('DropoutRate2', '0.6').replace(',', '.'))
        self.dropout_rate3 = float(dictionary.get('DropoutRate3', '0.7').replace(',', '.'))
        self.l2_regularization = float(dictionary.get('L2Regularization', '0.01').replace(',', '.'))
        self.learning_rate = float(dictionary.get('LearningRate', '0.0005').replace(',', '.'))
        self.weight_decay = float(dictionary.get('WeightDecay', '0.01').replace(',', '.'))
        
        # Параметри для навчання
        self.mining_strategy = str(dictionary.get('MiningStrategy', 'hard'))  # hard, semi-hard, easy
        self.distance_metric = str(dictionary.get('DistanceMetric', 'euclidean'))  # euclidean, cosine
        
        print(f"{Fore.CYAN}📊 Metric Learning Configuration:{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  ✨ Embedding Dimension: {self.embedding_dim}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  ✨ Margin: {self.margin}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  ✨ Alpha: {self.alpha}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  ✨ Mining Strategy: {self.mining_strategy}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}  🛡️  Dropout Rates: {self.dropout_rate1}, {self.dropout_rate2}, {self.dropout_rate3}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}  📏 L2 Regularization: {self.l2_regularization}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}  🔥 Learning Rate: {self.learning_rate}{Style.RESET_ALL}")


class TripletLoss(tf.keras.losses.Loss):
    """Реалізація Triplet Loss для Metric Learning"""
    
    def __init__(self, margin=0.5, name="triplet_loss"):
        super().__init__(name=name)
        self.margin = margin
    
    def call(self, y_true, y_pred):
        """
        y_pred: concatenated embeddings shape (batch_size, 3 * embedding_dim)
        y_true: не використовується
        """
        batch_size = tf.shape(y_pred)[0]
        embedding_dim = tf.shape(y_pred)[1] // 3
        
        # Розділяємо embeddings на anchor, positive, negative
        anchor = y_pred[:, :embedding_dim]
        positive = y_pred[:, embedding_dim:2*embedding_dim]
        negative = y_pred[:, 2*embedding_dim:]
        
        # Нормалізуємо embeddings для обчислення відстаней
        anchor_norm = tf.nn.l2_normalize(anchor, axis=1)
        positive_norm = tf.nn.l2_normalize(positive, axis=1)
        negative_norm = tf.nn.l2_normalize(negative, axis=1)
        
        # Обчислюємо косинусні відстані (більш стабільні)
        pos_sim = tf.reduce_sum(anchor_norm * positive_norm, axis=1)
        neg_sim = tf.reduce_sum(anchor_norm * negative_norm, axis=1)
        
        # Конвертуємо подібність в відстань
        pos_dist = 1.0 - pos_sim
        neg_dist = 1.0 - neg_sim
        
        # Triplet loss з додатковою стабілізацією
        basic_loss = tf.maximum(0.0, pos_dist - neg_dist + self.margin)
        
        # Додаємо регуляризацію норм для стабільності
        anchor_norm_penalty = tf.reduce_mean(tf.square(tf.norm(anchor, axis=1) - 1.0))
        positive_norm_penalty = tf.reduce_mean(tf.square(tf.norm(positive, axis=1) - 1.0))
        negative_norm_penalty = tf.reduce_mean(tf.square(tf.norm(negative, axis=1) - 1.0))
        
        norm_penalty = 0.01 * (anchor_norm_penalty + positive_norm_penalty + negative_norm_penalty)
        
        total_loss = tf.reduce_mean(basic_loss) + norm_penalty
        
        return total_loss


class ContrastiveLoss(tf.keras.losses.Loss):
    """Реалізація Contrastive Loss"""
    
    def __init__(self, margin=1.0, name="contrastive_loss"):
        super().__init__(name=name)
        self.margin = margin
    
    def call(self, y_true, y_pred):
        """
        y_true: labels (1 for similar, 0 for dissimilar)
        y_pred: pairwise distances
        """
        square_pred = tf.square(y_pred)
        margin_square = tf.square(tf.maximum(self.margin - y_pred, 0))
        
        loss = y_true * square_pred + (1 - y_true) * margin_square
        return tf.reduce_mean(loss)


class CenterLoss(tf.keras.layers.Layer):
    """Реалізація Center Loss для покращення внутрішньокласової компактності"""
    
    def __init__(self, num_classes, embedding_dim, alpha=0.5, name="center_loss"):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.alpha = alpha
        
        # Ініціалізуємо центри класів
        self.centers = self.add_weight(
            name="centers",
            shape=(num_classes, embedding_dim),
            initializer="random_normal",
            trainable=False
        )
    
    def call(self, inputs):
        """
        inputs: [embeddings, labels]
        """
        embeddings, labels = inputs
        labels = tf.cast(labels, tf.int32)
        
        # Отримуємо центри для кожного зразка
        centers_batch = tf.gather(self.centers, labels)
        
        # Обчислюємо center loss
        center_loss = tf.reduce_mean(tf.square(embeddings - centers_batch))
        
        # Простіше оновлення центрів
        for class_id in range(self.num_classes):
            mask = tf.equal(labels, class_id)
            if tf.reduce_sum(tf.cast(mask, tf.float32)) > 0:
                class_embeddings = tf.boolean_mask(embeddings, mask)
                class_mean = tf.reduce_mean(class_embeddings, axis=0)
                
                # Оновлюємо центр класу
                old_center = self.centers[class_id]
                new_center = old_center + self.alpha * (class_mean - old_center)
                self.centers[class_id].assign(new_center)
        
        return center_loss


class ArcFaceLoss(tf.keras.losses.Loss):
    """Реалізація ArcFace Loss для покращення розділювальної здатності"""
    
    def __init__(self, num_classes, scale=30.0, margin=0.5, name="arcface_loss"):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        
    def call(self, y_true, y_pred):
        """
        y_true: one-hot encoded labels
        y_pred: normalized features and weights multiplication result
        """
        # Нормалізуємо предикції
        y_pred_normalized = tf.nn.l2_normalize(y_pred, axis=1)
        
        # Обчислюємо косинус кута
        cosine = y_pred_normalized
        
        # Обчислюємо синус та новий косинус з margin
        sine = tf.sqrt(1.0 - tf.square(cosine))
        phi = cosine * tf.cos(self.margin) - sine * tf.sin(self.margin)
        
        # Застосовуємо margin тільки до правильних класів
        output = tf.where(y_true == 1, phi, cosine)
        output = output * self.scale
        
        # Sparse categorical crossentropy
        return tf.keras.losses.sparse_categorical_crossentropy(
            y_true=tf.argmax(y_true, axis=1),
            y_pred=output,
            from_logits=True
        )


class MetricLearningModel:
    """Головний клас для Metric Learning моделі"""
    
    def __init__(self, num_classes: int, input_shape: Tuple, config: MetricLearningConfig):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.config = config
        self.model = None
        self.embedding_model = None
        
    def create_backbone(self) -> tf.keras.Model:
        """Створює backbone мережу для вилучення ознак"""
        inputs = keras.Input(shape=self.input_shape, name="input_image")
        
        # Нормалізація
        x = layers.Rescaling(1.0 / 255)(inputs)
        
        # Конволюційні блоки з покращеною архітектурою
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(self.config.dropout_rate1)(x)  # Використовуємо параметр з config
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(self.config.dropout_rate1)(x)  # Використовуємо параметр з config
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(self.config.dropout_rate2)(x)  # Використовуємо параметр з config
        
        x = layers.GlobalAveragePooling2D()(x)
        
        # Embedding layers з конфігурованою регуляризацією
        x = layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(self.config.l2_regularization))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.config.dropout_rate2)(x)  # Використовуємо параметр з config
        
        x = layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(self.config.l2_regularization))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.config.dropout_rate3)(x)  # Використовуємо параметр з config
        
        # Фінальний embedding layer БЕЗ L2 нормалізації для класифікації
        embeddings = layers.Dense(self.config.embedding_dim, activation=None, name="embeddings")(x)
        
        # Додаємо невелику активацію для стабільності (але не L2 нормалізацію)
        embeddings = tf.nn.tanh(embeddings) * 5.0  # Обмежуємо до [-5, 5]
        
        backbone = keras.Model(inputs, embeddings, name="backbone")
        
        print(f"{Fore.GREEN}✅ Backbone created WITHOUT L2 normalization: {backbone.input_shape} -> {backbone.output_shape}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}📊 Backbone parameters: {backbone.count_params():,}{Style.RESET_ALL}")
        
        return backbone
    
    def create_triplet_model(self) -> tf.keras.Model:
        """Створює модель для Triplet Learning"""
        backbone = self.create_backbone()
        
        # Входи для anchor, positive, negative
        anchor_input = keras.Input(shape=self.input_shape, name="anchor")
        positive_input = keras.Input(shape=self.input_shape, name="positive")
        negative_input = keras.Input(shape=self.input_shape, name="negative")
        
        # Отримуємо embeddings
        anchor_embedding = backbone(anchor_input)
        positive_embedding = backbone(positive_input)
        negative_embedding = backbone(negative_input)
        
        # Об'єднуємо для loss функції
        embeddings = layers.Concatenate(name="triplet_embeddings")([
            anchor_embedding, positive_embedding, negative_embedding
        ])
        
        model = keras.Model(
            inputs=[anchor_input, positive_input, negative_input],
            outputs=embeddings,
            name="triplet_model"
        )
        
        # Компілюємо з triplet loss та покращеним оптимізатором
        optimizer = keras.optimizers.Adam(
            learning_rate=0.0001,  # Менший learning rate для стабільності
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        )
        
        model.compile(
            optimizer=optimizer,
            loss=TripletLoss(margin=self.config.margin),
            metrics=['mae']  # Додаємо метрику для моніторингу
        )
        
        self.embedding_model = backbone
        return model
    
    def create_center_loss_model(self) -> tf.keras.Model:
        """Створює модель з Center Loss"""
        backbone = self.create_backbone()
        
        inputs = keras.Input(shape=self.input_shape, name="input")
        labels = keras.Input(shape=(), dtype=tf.int32, name="labels")
        
        # Отримуємо embeddings
        embeddings = backbone(inputs)
        
        # Center Loss шар
        center_loss_layer = CenterLoss(
            num_classes=self.num_classes,
            embedding_dim=self.config.embedding_dim,
            alpha=self.config.center_loss_alpha
        )
        
        center_loss_value = center_loss_layer([embeddings, labels])
        
        # Класифікаційний шар
        predictions = layers.Dense(self.num_classes, activation='softmax', name="predictions")(embeddings)
        
        model = keras.Model(
            inputs=[inputs, labels],
            outputs=[predictions, center_loss_value],
            name="center_loss_model"
        )
        
        # Компілюємо з комбінованою loss функцією
        def combined_loss(y_true, y_pred):
            # y_pred містить [predictions, center_loss_value]
            predictions, center_loss = y_pred
            
            # Класифікаційна loss
            classification_loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, predictions)
            
            # Загальна loss
            total_loss = classification_loss + self.config.center_loss_factor * center_loss
            return total_loss
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=lambda y_true, y_pred: combined_loss(y_true, y_pred),
            metrics=["accuracy"]
        )
        
        self.embedding_model = backbone
        return model


class TripletDataGenerator:
    """Генератор триплетів для навчання"""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, batch_size: int = 32):
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.label_to_indices = self._build_label_index()
        
    def _build_label_index(self) -> dict:
        """Створює індекс міток для швидкого пошуку"""
        label_to_indices = {}
        for idx, label in enumerate(self.labels):
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        return label_to_indices
    
    def generate_triplets(self, strategy: str = "hard") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Генерує триплети для навчання"""
        anchors = []
        positives = []
        negatives = []
        
        for _ in range(self.batch_size):
            # Вибираємо anchor
            anchor_label = random.choice(list(self.label_to_indices.keys()))
            anchor_idx = random.choice(self.label_to_indices[anchor_label])
            
            # Вибираємо positive (той же клас)
            positive_indices = [idx for idx in self.label_to_indices[anchor_label] if idx != anchor_idx]
            if not positive_indices:
                positive_idx = anchor_idx  # Fallback
            else:
                positive_idx = random.choice(positive_indices)
            
            # Вибираємо negative (інший клас)
            negative_labels = [label for label in self.label_to_indices.keys() if label != anchor_label]
            negative_label = random.choice(negative_labels)
            negative_idx = random.choice(self.label_to_indices[negative_label])
            
            anchors.append(self.images[anchor_idx])
            positives.append(self.images[positive_idx])
            negatives.append(self.images[negative_idx])
        
        return (
            np.array(anchors, dtype=np.float32),
            np.array(positives, dtype=np.float32),
            np.array(negatives, dtype=np.float32)
        )
    
    def __call__(self, embedding_dim=128):
        """Генератор для keras.fit"""
        while True:
            anchors, positives, negatives = self.generate_triplets()
            # Dummy targets для triplet loss
            dummy_targets = np.zeros((self.batch_size, 3 * embedding_dim))
            yield [anchors, positives, negatives], dummy_targets


class MetricLearningEvaluator:
    """Клас для оцінки якості Metric Learning"""
    
    def __init__(self, embedding_model: tf.keras.Model):
        self.embedding_model = embedding_model
    
    def compute_embeddings(self, images: np.ndarray) -> np.ndarray:
        """Обчислює embeddings для зображень"""
        return self.embedding_model.predict(images)
    
    def evaluate_retrieval(self, query_images: np.ndarray, query_labels: np.ndarray,
                          gallery_images: np.ndarray, gallery_labels: np.ndarray,
                          k: int = 5) -> dict:
        """Оцінює якість пошуку зображень"""
        query_embeddings = self.compute_embeddings(query_images)
        gallery_embeddings = self.compute_embeddings(gallery_images)
        
        # Обчислюємо відстані
        distances = euclidean_distances(query_embeddings, gallery_embeddings)
        
        # Для кожного запиту знаходимо k найближчих
        results = {
            'recall_at_k': [],
            'precision_at_k': [],
            'map_at_k': []
        }
        
        for i, query_label in enumerate(query_labels):
            # Сортуємо за відстанню
            sorted_indices = np.argsort(distances[i])[:k]
            retrieved_labels = gallery_labels[sorted_indices]
            
            # Обчислюємо метрики
            relevant = np.sum(retrieved_labels == query_label)
            total_relevant = np.sum(gallery_labels == query_label)
            
            recall = relevant / max(total_relevant, 1)
            precision = relevant / k
            
            results['recall_at_k'].append(recall)
            results['precision_at_k'].append(precision)
        
        # Усереднюємо результати
        return {
            'recall@{}'.format(k): np.mean(results['recall_at_k']),
            'precision@{}'.format(k): np.mean(results['precision_at_k']),
            'mean_recall@{}'.format(k): np.mean(results['recall_at_k'])
        }
    
    def visualize_embeddings(self, images: np.ndarray, labels: np.ndarray, 
                           save_path: str = None) -> None:
        """Візуалізує embeddings за допомогою t-SNE"""
        if not TSNE_AVAILABLE or not MATPLOTLIB_AVAILABLE:
            print(f"{Fore.YELLOW}⚠️  Visualization is unavailable because dependencies are missing{Style.RESET_ALL}")
            return
            
        print(f"{Fore.CYAN}🎨 Creating embedding visualization...{Style.RESET_ALL}")
        
        embeddings = self.compute_embeddings(images)
        
        # Застосовуємо t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Створюємо візуалізацію
        plt.figure(figsize=(12, 8))
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                       c=[colors[i]], label=f'Class {label}', alpha=0.7)
        
        plt.legend()
        plt.title('t-SNE Visualization of Learned Embeddings')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"{Fore.GREEN}✅ Visualization saved: {save_path}{Style.RESET_ALL}")
        
        plt.show()


def train_metric_learning_model(images: np.ndarray, labels: np.ndarray, 
                               config: MetricLearningConfig, 
                               model_type: str = "triplet",
                               epochs: int = 50) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Навчає Metric Learning модель
    
    Args:
        images: Масив зображень
        labels: Масив міток
        config: Конфігурація Metric Learning
        model_type: Тип моделі ("triplet", "center_loss")
        epochs: Кількість епох
    
    Returns:
        Tuple[навчена модель, embedding модель]
    """
    print(f"{Fore.CYAN}🚀 Starting Metric Learning model training ({model_type})...{Style.RESET_ALL}")
    
    num_classes = len(np.unique(labels))
    input_shape = images.shape[1:]
    
    # Створюємо модель
    ml_model = MetricLearningModel(num_classes, input_shape, config)
    
    if model_type == "triplet":
        model = ml_model.create_triplet_model()
        
        # Створюємо генератор триплетів
        triplet_generator = TripletDataGenerator(images, labels, batch_size=32)
        
        # Навчаємо модель
        history = model.fit(
            triplet_generator(embedding_dim=config.embedding_dim),
            steps_per_epoch=len(images) // 32,
            epochs=epochs,
            verbose=1
        )
        
    elif model_type == "center_loss":
        model = ml_model.create_center_loss_model()
        
        # Підготовляємо дані для center loss
        train_data = {
            "input": images,
            "labels": labels
        }
        train_targets = {
            "predictions": labels,
            "embeddings": labels  # Dummy targets для center loss
        }
        
        # Навчаємо модель
        history = model.fit(
            train_data,
            train_targets,
            batch_size=32,
            epochs=epochs,
            validation_split=0.2,
            verbose=1
        )
    
    print(f"{Fore.GREEN}✅ Training completed!{Style.RESET_ALL}")
    
    return model, ml_model.embedding_model


# Приклад використання
if __name__ == "__main__":
    print(f"{Fore.CYAN}🎯 Testing the Metric Learning module{Style.RESET_ALL}")
    
    # Створюємо тестові дані
    np.random.seed(42)
    test_images = np.random.rand(1000, 64, 64, 3).astype(np.float32)
    test_labels = np.random.randint(0, 10, 1000)
    
    # Конфігурація
    config = MetricLearningConfig({
        'EmbeddingDim': '128',
        'Margin': '0.5',
        'Alpha': '0.2'
    })
    
    # Навчаємо модель
    model, embedding_model = train_metric_learning_model(
        test_images, test_labels, config, model_type="triplet", epochs=5
    )
    
    # Оцінюємо якість
    evaluator = MetricLearningEvaluator(embedding_model)
    metrics = evaluator.evaluate_retrieval(
        test_images[:100], test_labels[:100],
        test_images[100:200], test_labels[100:200],
        k=5
    )
    
    print(f"{Fore.GREEN}📊 Evaluation results:{Style.RESET_ALL}")
    for metric, value in metrics.items():
        print(f"  {Fore.YELLOW}✨ {metric}: {value:.4f}{Style.RESET_ALL}")
