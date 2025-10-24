# Інструкції для AI агентів - Проект ML-PY

## 🎯 Огляд проекту

ML-PY - це комплексна система машинного навчання з фокусом на **класифікацію зображень** та **Metric Learning**. Проект використовує TensorFlow/Keras з передовими техніками навчання представлень та користувацькою архітектурою моделей.

## 🏗️ Архітектура проекту

### Основні компоненти:
- **`TenserflowML.py`** - головний файл навчання з інтегрованим Metric Learning
- **`metric_learning.py`** - повна реалізація Triplet Loss, Center Loss, ArcFace
- **`embedding_analyzer.py`** - аналіз та візуалізація якості embeddings
- **`Predict.py`** - інференс та передбачення
- **`konvertToOnix.py`** - конвертація моделей у ONNX формат

### Структура даних:
```
DATASET/
├── SAMPLES/           # Навчальні зображення
│   ├── class1/       # Папки класів
│   ├── class2/
│   └── ...
├── Settings.txt      # Конфігурація навчання
└── models/          # Збережені моделі
```

## ⚙️ Конфігурація через Settings.txt

Проект використовує **текстовий конфігураційний файл** з форматом `ключ: значення`:

```
Device: C2S10
Epochs: 20
BatchSize: 32
Colour: RGB                    # RGB або Gray
ImgDim: 128                   # Розмір зображень
ValidSplit: 0.2               # Розділ валідації
ChooseModeMl: ResNet50        # Тип архітектури

# Metric Learning параметри
UseMetricLearning: true       # Увімкнути Metric Learning
MetricLearningType: triplet   # triplet, center_loss
EmbeddingDim: 128            # Розмірність embeddings
TripletMargin: 0.5           # Margin для Triplet Loss
```

## 🔄 Ключові workflow

### Навчання моделі:
1. Читання конфігурації з `Settings.txt` через `read_dictionary()`
2. Завантаження датасету з `OpenDatSet()` - автоматичне створення міток з назв папок
3. Вибір між стандартним навчанням або Metric Learning
4. Збереження в форматах `.keras`, `.h5` та ONNX

### Metric Learning pipeline:
```python
# Автоматична інтеграція при UseMetricLearning: true
ml_config = MetricLearningConfig(config_dict)
model, embedding_model = train_metric_learning_model(
    images, labels, ml_config, model_type="triplet"
)
```

## 🎨 Стилі та конвенції

### Кольорове виведення з colorama:
```python
print(f"{Fore.CYAN}🚀 Starting process...{Style.RESET_ALL}")
print(f"{Fore.GREEN}✅ Success message{Style.RESET_ALL}")
print(f"{Fore.RED}❌ Error message{Style.RESET_ALL}")
print(f"{Fore.YELLOW}⚠️ Warning message{Style.RESET_ALL}")
```

### Емодзі у логах:
- 🚀 початок процесів
- ✅ успішні операції  
- ❌ помилки
- ⚠️ попередження
- 📊 статистики/метрики
- 🎯 Metric Learning операції

### Обробка помилок:
```python
try:
    # Операція
    print(f"{Fore.GREEN}✅ Operation completed{Style.RESET_ALL}")
except Exception as e:
    print(f"{Fore.RED}❌ Error: {e}{Style.RESET_ALL}")
    raise RuntimeError(f"Detailed error context: {e}")
```

## 🧠 Metric Learning специфіка

### Підтримувані алгоритми:
- **Triplet Loss** - навчання через anchor/positive/negative триплети
- **Center Loss** - мінімізація внутрішньокласових відстаней
- **Contrastive Loss** - парні порівняння
- **ArcFace Loss** - angular margin для кращого розділення

### Генерація даних:
```python
# TripletDataGenerator автоматично створює збалансовані триплети
generator = TripletDataGenerator(images, labels, batch_size=32)
anchors, positives, negatives = generator.generate_triplets()
```

### Оцінка якості:
```python
# MetricLearningEvaluator для Recall@K, Precision@K
evaluator = MetricLearningEvaluator(embedding_model)
metrics = evaluator.evaluate_retrieval(query, gallery, k=5)
```

## 🔧 Інтеграційні точки

### З основним навчанням:
- Metric Learning активується через параметр `UseMetricLearning: true`
- Автоматичне додавання класифікаційного шару поверх embeddings
- Збереження як embedding_model так і класифікаційної моделі

### З ONNX конвертацією:
```python
konvertToOnix.load_and_convert_model(model_path, device)
```

### З візуалізацією:
```python
# EmbeddingAnalyzer для t-SNE, UMAP, статистик
analyzer = EmbeddingAnalyzer(embedding_model)
analyzer.generate_comprehensive_report("output_dir")
```

## ⚠️ Важливі особливості

### Завантаження/збереження моделей:
- `load_or_create_model()` обробляє зміни в архітектурі
- Автоматичне перенесення ваг при зміні кількості класів
- Детальне логування конфліктів розмірів

### Обробка кольорів:
```python
# Автоматична адаптація під RGB/Grayscale
if config.Colour == 'RGB':
    input_shape = (config.ImgDim, config.ImgDim, 3)
else:
    input_shape = (config.ImgDim, config.ImgDim, 1)
```

### GPU оптимізація:
```python
# Автоматичне виявлення та налаштування GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

## 📁 Ключові файли для розуміння

1. **`TenserflowML.py:498-600`** - функція `Fit()` з логікою Metric Learning
2. **`metric_learning.py:200-350`** - класи MetricLearningModel та loss функції  
3. **`TenserflowML.py:45-75`** - клас Config з усіма параметрами
4. **`TenserflowML.py:350-450`** - `load_or_create_model()` з обробкою конфліктів

## 🚀 Поради для розробки

### При додаванні нових функцій:
- Дотримуйтесь кольорового логування
- Додавайте параметри в клас Config  
- Тестуйте з обома режимами (стандартний/Metric Learning)
- Документуйте у README_MetricLearning.md

### При налагодженні:
- Використовуйте `test_metric_learning.py` для перевірки компонентів
- `demo_metric_learning.py` для функціональних тестів
- EmbeddingAnalyzer для аналізу якості навчання

### При роботі з конфігурацією:
- Всі нові параметри додавати в Config.__init__()
- Підтримувати зворотну сумісність через .get() з default значеннями
- Валідувати типи даних (int, float, bool, str)