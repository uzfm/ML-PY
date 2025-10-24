#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Утиліти для аналізу та візуалізації Metric Learning
Інструменти для глибокого аналізу якості навчених embeddings
"""

from colorama import Fore, Style, init
init(autoreset=True)

import tensorflow as tf
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
import pandas as pd
from typing import List, Tuple, Optional
import os

# Опціональні імпорти
try:
    from sklearn.manifold import TSNE
    TSNE_AVAILABLE = True
except ImportError:
    TSNE_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


class EmbeddingAnalyzer:
    """Клас для детального аналізу embeddings"""
    
    def __init__(self, embedding_model: tf.keras.Model, class_names: Optional[List[str]] = None):
        self.embedding_model = embedding_model
        self.embeddings = None
        self.labels = None
        self.images = None
        self.class_names = class_names
    
    def get_class_name(self, class_idx) -> str:
        """Повертає назву класу за індексом"""
        # Конвертуємо в int, якщо це numpy тип
        idx = int(class_idx)
        if self.class_names and idx < len(self.class_names):
            return self.class_names[idx]
        return f"Клас_{idx}"
    
    def compute_embeddings(self, images: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Обчислює embeddings для зображень"""
        print(f"{Fore.CYAN}🧠 Обчислення embeddings...{Style.RESET_ALL}")
        
        self.images = images
        self.labels = labels
        self.embeddings = self.embedding_model.predict(images, verbose=0)
        
        print(f"{Fore.GREEN}✅ Embeddings готові! Розмір: {self.embeddings.shape}{Style.RESET_ALL}")
        return self.embeddings
    
    def analyze_embedding_distribution(self, save_path: Optional[str] = None) -> dict:
        """Аналізує розподіл embeddings"""
        print(f"{Fore.CYAN}📊 Аналіз розподілу embeddings...{Style.RESET_ALL}")
        
        if self.embeddings is None:
            raise ValueError("Спочатку обчисліть embeddings за допомогою compute_embeddings()")
        
        # Статистики розподілу
        stats = {
            'mean': np.mean(self.embeddings),
            'std': np.std(self.embeddings),
            'min': np.min(self.embeddings),
            'max': np.max(self.embeddings),
            'norm_mean': np.mean(np.linalg.norm(self.embeddings, axis=1)),
            'norm_std': np.std(np.linalg.norm(self.embeddings, axis=1))
        }
        
        if not MATPLOTLIB_AVAILABLE:
            print(f"{Fore.YELLOW}⚠️  Matplotlib недоступний - пропускаємо візуалізацію{Style.RESET_ALL}")
            return stats
        
        # Візуалізація
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Гістограма значень embeddings
        axes[0, 0].hist(self.embeddings.flatten(), bins=50, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Розподіл значень embeddings')
        axes[0, 0].set_xlabel('Значення')
        axes[0, 0].set_ylabel('Частота')
        
        # Гістограма норм embeddings
        norms = np.linalg.norm(self.embeddings, axis=1)
        axes[0, 1].hist(norms, bins=30, alpha=0.7, color='lightcoral')
        axes[0, 1].set_title('Розподіл норм embeddings')
        axes[0, 1].set_xlabel('Норма')
        axes[0, 1].set_ylabel('Частота')
        
        # Кореляційна матриця (перші 20 dimensions)
        corr_matrix = np.corrcoef(self.embeddings[:, :20].T)
        im = axes[1, 0].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 0].set_title('Кореляційна матриця (перші 20 dim)')
        plt.colorbar(im, ax=axes[1, 0])
        
        # Розподіл по класах
        unique_labels = np.unique(self.labels)
        for label in unique_labels:
            mask = self.labels == label
            class_norms = norms[mask]
            class_name = self.get_class_name(label)
            axes[1, 1].hist(class_norms, bins=20, alpha=0.5, label=class_name)
        axes[1, 1].set_title('Розподіл норм по класах')
        axes[1, 1].set_xlabel('Норма')
        axes[1, 1].set_ylabel('Частота')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"{Fore.GREEN}💾 Аналіз збережено: {save_path}{Style.RESET_ALL}")
        
        plt.show()
        
        # Виводимо статистики
        print(f"\n{Fore.YELLOW}📈 Статистики embeddings:{Style.RESET_ALL}")
        for key, value in stats.items():
            print(f"  {Fore.GREEN}{key}: {value:.4f}{Style.RESET_ALL}")
        
        return stats
    
    def compute_class_centers(self) -> dict:
        """Обчислює центри класів та внутрішньокласові відстані"""
        print(f"{Fore.CYAN}🎯 Обчислення центрів класів...{Style.RESET_ALL}")
        
        unique_labels = np.unique(self.labels)
        class_centers = {}
        class_stats = {}
        
        for label in unique_labels:
            mask = self.labels == label
            class_embeddings = self.embeddings[mask]
            
            # Центр класу
            center = np.mean(class_embeddings, axis=0)
            class_centers[label] = center
            
            # Статистики класу
            intra_distances = np.linalg.norm(class_embeddings - center, axis=1)
            class_stats[label] = {
                'count': np.sum(mask),
                'mean_intra_distance': np.mean(intra_distances),
                'std_intra_distance': np.std(intra_distances),
                'max_intra_distance': np.max(intra_distances)
            }
        
        # Міжкласові відстані з назвами класів
        inter_class_distances = {}
        for i, label1 in enumerate(unique_labels):
            for j, label2 in enumerate(unique_labels):
                if i < j:
                    dist = np.linalg.norm(class_centers[label1] - class_centers[label2])
                    inter_class_distances[(label1, label2)] = dist
        
        return class_centers, class_stats, inter_class_distances
    
    def visualize_embeddings_3d(self, method: str = 'tsne', save_path: Optional[str] = None):
        """Створює 3D візуалізацію embeddings"""
        if not PLOTLY_AVAILABLE:
            print(f"{Fore.YELLOW}⚠️  Plotly недоступний - пропускаємо 3D візуалізацію{Style.RESET_ALL}")
            return
            
        print(f"{Fore.CYAN}🌐 Створення 3D візуалізації ({method})...{Style.RESET_ALL}")
        
        if method.lower() == 'tsne':
            if not TSNE_AVAILABLE:
                print(f"{Fore.YELLOW}⚠️  TSNE недоступний, використовуємо PCA{Style.RESET_ALL}")
                reducer = PCA(n_components=3)
            else:
                reducer = TSNE(n_components=3, random_state=42, perplexity=30)
        elif method.lower() == 'umap':
            if not UMAP_AVAILABLE:
                print(f"{Fore.YELLOW}⚠️  UMAP недоступний, використовуємо PCA{Style.RESET_ALL}")
                reducer = PCA(n_components=3)
            else:
                reducer = umap.UMAP(n_components=3, random_state=42)
        elif method.lower() == 'pca':
            reducer = PCA(n_components=3)
        else:
            raise ValueError("method має бути 'tsne', 'umap' або 'pca'")
        
        embeddings_3d = reducer.fit_transform(self.embeddings)
        
        # Створюємо 3D scatter plot
        unique_labels = np.unique(self.labels)
        fig = go.Figure()
        
        for label in unique_labels:
            mask = self.labels == label
            class_name = self.get_class_name(label)
            fig.add_trace(go.Scatter3d(
                x=embeddings_3d[mask, 0],
                y=embeddings_3d[mask, 1], 
                z=embeddings_3d[mask, 2],
                mode='markers',
                marker=dict(size=5, opacity=0.7),
                name=class_name
            ))
        
        fig.update_layout(
            title=f'3D Візуалізація Embeddings ({method.upper()})',
            scene=dict(
                xaxis_title=f'{method.upper()} 1',
                yaxis_title=f'{method.upper()} 2',
                zaxis_title=f'{method.upper()} 3'
            ),
            margin=dict(l=0, r=0, b=0, t=40)
        )
        
        if save_path:
            fig.write_html(save_path)
            print(f"{Fore.GREEN}💾 3D візуалізація збережена: {save_path}{Style.RESET_ALL}")
        
        fig.show()
    
    def analyze_clustering_quality(self) -> dict:
        """Аналізує якість кластеризації embeddings"""
        print(f"{Fore.CYAN}🔍 Аналіз якості кластеризації...{Style.RESET_ALL}")
        
        # K-means кластеризація
        n_clusters = len(np.unique(self.labels))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.embeddings)
        
        # Метрики якості
        silhouette = silhouette_score(self.embeddings, self.labels)
        silhouette_kmeans = silhouette_score(self.embeddings, cluster_labels)
        ari = adjusted_rand_score(self.labels, cluster_labels)
        
        metrics = {
            'silhouette_true_labels': silhouette,
            'silhouette_kmeans': silhouette_kmeans,
            'adjusted_rand_index': ari,
            'n_clusters': n_clusters
        }
        
        print(f"\n{Fore.YELLOW}🎯 Метрики кластеризації:{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}Silhouette (справжні мітки): {silhouette:.4f}{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}Silhouette (K-means): {silhouette_kmeans:.4f}{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}Adjusted Rand Index: {ari:.4f}{Style.RESET_ALL}")
        
        return metrics
    
    def create_similarity_heatmap(self, max_samples: int = 100, save_path: Optional[str] = None):
        """Створює heatmap подібності між зразками"""
        print(f"{Fore.CYAN}🔥 Створення heatmap подібності...{Style.RESET_ALL}")
        
        if not MATPLOTLIB_AVAILABLE or not SEABORN_AVAILABLE:
            print(f"{Fore.YELLOW}⚠️  Matplotlib або Seaborn недоступні - пропускаємо heatmap{Style.RESET_ALL}")
            return
        
        # Обмежуємо кількість зразків для швидкості
        if len(self.embeddings) > max_samples:
            indices = np.random.choice(len(self.embeddings), max_samples, replace=False)
            embeddings_subset = self.embeddings[indices]
            labels_subset = self.labels[indices]
        else:
            embeddings_subset = self.embeddings
            labels_subset = self.labels
        
        # Обчислюємо матрицю подібності (косинусна подібність)
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(embeddings_subset)
        
        # Створюємо heatmap
        plt.figure(figsize=(12, 10))
        
        # Сортуємо по мітках для кращої візуалізації
        sorted_indices = np.argsort(labels_subset)
        similarity_sorted = similarity_matrix[sorted_indices][:, sorted_indices]
        labels_sorted = labels_subset[sorted_indices]
        
        # Створюємо heatmap
        sns.heatmap(similarity_sorted, 
                   cmap='viridis', 
                   vmin=0, vmax=1,
                   cbar_kws={'label': 'Косинусна подібність'})
        
        plt.title('Матриця подібності між embeddings з назвами класів')
        plt.xlabel('Зразок')
        plt.ylabel('Зразок')
        
        # Додаємо мітки класів з назвами
        unique_labels = np.unique(labels_sorted)
        tick_positions = []
        tick_labels = []
        for label in unique_labels:
            indices = np.where(labels_sorted == label)[0]
            if len(indices) > 0:
                tick_positions.append((indices[0] + indices[-1]) / 2)
                class_name = self.get_class_name(int(label))
                tick_labels.append(class_name)
        
        plt.xticks(tick_positions, tick_labels, rotation=45, ha='right')
        plt.yticks(tick_positions, tick_labels)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"{Fore.GREEN}💾 Heatmap збережена: {save_path}{Style.RESET_ALL}")
        
        plt.close()  # Закриваємо фігуру після збереження
    
    def generate_comprehensive_report(self, output_dir: str = "embedding_analysis"):
        """Генерує повний звіт про embeddings"""
        print(f"{Fore.CYAN}📋 Генерація повного звіту...{Style.RESET_ALL}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Аналіз розподілу
        distribution_stats = self.analyze_embedding_distribution(
            save_path=os.path.join(output_dir, "distribution_analysis.png")
        )
        
        # 2. Центри класів
        centers, class_stats, inter_distances = self.compute_class_centers()
        
        # 3. Якість кластеризації
        clustering_metrics = self.analyze_clustering_quality()
        
        # 4. Heatmap подібності
        self.create_similarity_heatmap(
            save_path=os.path.join(output_dir, "similarity_heatmap.png")
        )
        
        # 5. 3D візуалізації
        for method in ['tsne', 'pca']:
            try:
                self.visualize_embeddings_3d(
                    method=method,
                    save_path=os.path.join(output_dir, f"3d_visualization_{method}.html")
                )
            except Exception as e:
                print(f"{Fore.YELLOW}⚠️  Помилка при створенні {method} візуалізації: {e}{Style.RESET_ALL}")
        
        # 6. Створюємо текстовий звіт
        report_path = os.path.join(output_dir, "embedding_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=== ЗВІТ ПРО АНАЛІЗ EMBEDDINGS ===\n\n")
            
            f.write("1. СТАТИСТИКИ РОЗПОДІЛУ:\n")
            for key, value in distribution_stats.items():
                f.write(f"   {key}: {value:.6f}\n")
            
            f.write("\n2. СТАТИСТИКИ КЛАСІВ:\n")
            for label, stats in class_stats.items():
                class_name = self.get_class_name(int(label))
                f.write(f"   {class_name} (Клас {label}):\n")
                for stat_name, stat_value in stats.items():
                    f.write(f"     {stat_name}: {stat_value}\n")
            
            f.write("\n3. МІЖКЛАСОВІ ВІДСТАНІ:\n")
            for pair, distance in inter_distances.items():
                class1_name = self.get_class_name(int(pair[0]))
                class2_name = self.get_class_name(int(pair[1]))
                f.write(f"   {class1_name} ↔ {class2_name}: {distance:.6f}\n")
            
            f.write("\n4. МЕТРИКИ КЛАСТЕРИЗАЦІЇ:\n")
            for metric, value in clustering_metrics.items():
                f.write(f"   {metric}: {value:.6f}\n")
        
        print(f"{Fore.GREEN}✅ Повний звіт створено в директорії: {output_dir}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}📁 Створені файли:{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}📊 distribution_analysis.png{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}🔥 similarity_heatmap.png{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}🌐 3d_visualization_*.html{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}📋 embedding_report.txt{Style.RESET_ALL}")


def compare_embeddings(embedding_models: List[tf.keras.Model], 
                      model_names: List[str],
                      test_images: np.ndarray, 
                      test_labels: np.ndarray,
                      output_dir: str = "embedding_comparison"):
    """Порівнює різні embedding моделі"""
    print(f"{Fore.CYAN}⚖️  Порівняння embedding моделей...{Style.RESET_ALL}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    for model, name in zip(embedding_models, model_names):
        print(f"\n{Fore.YELLOW}🔍 Аналізуємо модель: {name}{Style.RESET_ALL}")
        
        analyzer = EmbeddingAnalyzer(model)
        analyzer.compute_embeddings(test_images, test_labels)
        
        # Аналізуємо якість
        clustering_metrics = analyzer.analyze_clustering_quality()
        _, class_stats, inter_distances = analyzer.compute_class_centers()
        
        results[name] = {
            'clustering_metrics': clustering_metrics,
            'class_stats': class_stats,
            'inter_distances': inter_distances
        }
        
        # Створюємо індивідуальний звіт
        model_dir = os.path.join(output_dir, name.replace(' ', '_'))
        analyzer.generate_comprehensive_report(model_dir)
    
    # Створюємо порівняльний звіт
    comparison_path = os.path.join(output_dir, "model_comparison.txt")
    with open(comparison_path, 'w', encoding='utf-8') as f:
        f.write("=== ПОРІВНЯННЯ EMBEDDING МОДЕЛЕЙ ===\n\n")
        
        f.write("МЕТРИКИ КЛАСТЕРИЗАЦІЇ:\n")
        f.write(f"{'Модель':<20}{'Silhouette':<15}{'ARI':<15}\n")
        f.write("-" * 50 + "\n")
        
        for name, data in results.items():
            metrics = data['clustering_metrics']
            f.write(f"{name:<20}{metrics['silhouette_true_labels']:<15.4f}{metrics['adjusted_rand_index']:<15.4f}\n")
    
    print(f"{Fore.GREEN}✅ Порівняльний аналіз завершено в: {output_dir}{Style.RESET_ALL}")
    
    return results


# Приклад використання
if __name__ == "__main__":
    print(f"{Fore.CYAN}🔬 Тестування аналізатора embeddings{Style.RESET_ALL}")
    
    # Для демонстрації створюємо фіктивні дані
    np.random.seed(42)
    test_embeddings = np.random.randn(200, 64)  # 200 зразків, 64-мірні embeddings
    test_labels = np.random.randint(0, 5, 200)  # 5 класів
    
    # Симулюємо embedding модель
    class DummyModel:
        def predict(self, x, verbose=0):
            return test_embeddings[:len(x)]
    
    dummy_model = DummyModel()
    dummy_images = np.random.randn(200, 32, 32, 3)
    
    # Створюємо аналізатор
    analyzer = EmbeddingAnalyzer(dummy_model)
    analyzer.compute_embeddings(dummy_images, test_labels)
    
    # Генеруємо повний звіт
    analyzer.generate_comprehensive_report("demo_analysis")
    
    print(f"{Fore.GREEN}🎉 Демонстрація завершена!{Style.RESET_ALL}")