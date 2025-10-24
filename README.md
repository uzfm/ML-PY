

![image](https://github.com/user-attachments/assets/9ebadb26-b6da-40a6-a487-84888da3f22c)





# 🎯 Повна реалізація Metric Learning для ML-PY

## 📋 Огляд

Цей проект тепер включає повну реалізацію Metric Learning - передового підходу до машинного навчання, який фокусується на навчанні представлень (embeddings), що зберігають семантичну подібність між об'єктами.

## 🚀 Основні можливості

### ✨ Реалізовані алгоритми:
- **Triplet Loss** - навчання через триплети (anchor, positive, negative)
- **Contrastive Loss** - навчання через парні порівняння
- **Center Loss** - покращення внутрішньокласової компактності
- **ArcFace Loss** - покращення розділювальної здатності

### 🛠️ Інструменти аналізу:
- Детальний аналіз якості embeddings
- 3D візуалізація в t-SNE, UMAP, PCA
- Матриці подібності та кластеризація
- Порівняння різних методів

## 📁 Структура файлів

```
ML PY_NEW/
├── metric_learning.py          # Основна реалізація Metric Learning
├── embedding_analyzer.py       # Інструменти аналізу embeddings
├── demo_metric_learning.py     # Демонстраційні приклади
├── TenserflowML.py            # Головний файл (оновлений)
├── Settings_MetricLearning.txt # Приклад конфігурації
└── README_MetricLearning.md   # Ця документація
```

## ⚙️ Налаштування

### Приклад конфігурації `Settings.txt`:

```
Device: C2S10
Epochs: 20
BatchSize: 32
Colour: RGB
ImgDim: 128
ValidSplit: 0.2
ChooseModeMl: ResNet50

# Налаштування Metric Learning
UseMetricLearning: true
MetricLearningType: triplet
EmbeddingDim: 128
TripletMargin: 0.5
CenterLossAlpha: 0.5
CenterLossFactor: 0.003
```

### 📊 Параметри Metric Learning:

| Параметр | Опис | Типові значення |
|----------|------|-----------------|
| `UseMetricLearning` | Увімкнути Metric Learning | `true`/`false` |
| `MetricLearningType` | Тип алгоритму | `triplet`, `center_loss` |
| `EmbeddingDim` | Розмірність embeddings | `64`, `128`, `256` |
| `TripletMargin` | Margin для Triplet Loss | `0.2` - `1.0` |
| `CenterLossAlpha` | Швидкість оновлення центрів | `0.1` - `0.9` |
| `CenterLossFactor` | Вага Center Loss | `0.001` - `0.01` |

## 🎮 Використання

### 1. Базове навчання з Metric Learning

```python
# Запуск з Metric Learning
python TenserflowML.py "шлях_до_вашого_датасету"
```

### 2. Демонстрація всіх можливостей

```python
# Повна демонстрація
python demo_metric_learning.py
```

### 3. Детальний аналіз embeddings

```python
from embedding_analyzer import EmbeddingAnalyzer

# Створення аналізатора
analyzer = EmbeddingAnalyzer(your_embedding_model)

# Обчислення embeddings
analyzer.compute_embeddings(images, labels)

# Повний звіт
analyzer.generate_comprehensive_report("analysis_results")
```

## 📈 Переваги Metric Learning

### 🎯 Покращена якість:
- Краще розділення класів в просторі ознак
- Підвищена точність класифікації
- Стійкість до нових класів

### 🔍 Можливості пошуку:
- Семантичний пошук зображень
- Ранжування за подібністю
- Кластеризація та групування

### 📊 Аналітика:
- Візуалізація просторів ознак
- Метрики якості embeddings
- Порівняння різних підходів

## 🔧 Розширені можливості

### Власні Loss функції

```python
from metric_learning import TripletLoss, CenterLoss

# Створення власної loss функції
custom_loss = TripletLoss(margin=0.3)

# Використання в моделі
model.compile(
    optimizer='adam',
    loss=custom_loss
)
```

### Генерація триплетів

```python
from metric_learning import TripletDataGenerator

# Створення генератора
generator = TripletDataGenerator(images, labels, batch_size=32)

# Отримання триплетів
anchors, positives, negatives = generator.generate_triplets()
```

### Оцінка якості

```python
from metric_learning import MetricLearningEvaluator

# Створення оцінювача
evaluator = MetricLearningEvaluator(embedding_model)

# Оцінка пошуку
metrics = evaluator.evaluate_retrieval(
    query_images, query_labels,
    gallery_images, gallery_labels,
    k=5
)
```

## 📊 Приклади результатів

### Метрики якості:
- **Recall@5**: 0.85+ (відсоток релевантних результатів у топ-5)
- **Precision@5**: 0.90+ (точність топ-5 результатів)
- **Silhouette Score**: 0.7+ (якість кластеризації)

### Візуалізації:
- 2D/3D проекції embeddings
- Матриці подібності між класами
- Розподіл внутрішньо- та міжкласових відстаней

## 🚨 Поради по використанню

### ⚡ Оптимізація продуктивності:
- Використовуйте GPU для прискорення
- Налаштуйте розмір батча відповідно до пам'яті
- Експериментуйте з розмірністю embeddings

### 🎛️ Налаштування гіперпараметрів:
- Почніть з невеликого margin (0.2-0.5)
- Поступово збільшуйте embedding dimension
- Балансуйте швидкість навчання і якість

### 📋 Моніторинг навчання:
- Відстежуйте loss функції
- Перевіряйте якість embeddings після кожної епохи
- Використовуйте візуалізації для контролю

## 🔍 Troubleshooting

### Проблема: Низька якість embeddings
**Рішення**: 
- Збільште кількість епох
- Налаштуйте margin в Triplet Loss
- Перевірте баланс класів в даних

### Проблема: Повільне навчання
**Рішення**:
- Зменште batch size
- Використовуйте mixed precision
- Оптимізуйте генерацію триплетів

### Проблема: Переобучення
**Рішення**:
- Додайте регуляризацію
- Зменште розмірність embeddings
- Використайте dropout

## 📚 Література та ресурси

### 📖 Основні роботи:
- **FaceNet** (Schroff et al., 2015) - Triplet Loss
- **SphereFace** (Liu et al., 2017) - Angular margins
- **ArcFace** (Deng et al., 2019) - Additive angular margin

### 🔗 Корисні посилання:
- [Deep Metric Learning Survey](https://arxiv.org/abs/2002.08473)
- [Triplet Loss Explained](https://omoindrot.github.io/triplet-loss)
- [Center Loss Paper](https://ydwen.github.io/papers/WenECCV16.pdf)

## 🎉 Заключення

Реалізація Metric Learning значно розширює можливості вашого проекту ML-PY, додаючи передові техніки навчання представлень. Це відкриває нові можливості для:

- 🔍 Семантичного пошуку
- 📊 Кластеризації та аналізу
- 🎯 Покращення точності класифікації
- 🚀 Створення robust embeddings

Експериментуйте з різними налаштуваннями та методами, щоб знайти оптимальну конфігурацію для ваших даних!
