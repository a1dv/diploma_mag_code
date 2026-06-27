import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
import time

print("1. Генерация синтетического датасета взаимодействия...")
# Имитация логов взаимодействия с произвольными виджетами
data_size = 10000
np.random.seed(42)

texts = [
    "настройка базы данных", "ошибка 404", "как варить кофе", 
    "купить ноутбук", "документация API", "смешные коты",
    "интеграция Kafka", "установка драйверов", "рецепт пирога"
]
queries = np.random.choice(texts, data_size)

df = pd.DataFrame({
    'session_ctr': np.random.uniform(0.0, 1.0, data_size),
    'dwell_time': np.random.exponential(scale=30.0, size=data_size), # Время в секундах
    'interface_type': np.random.choice(['search', 'feed', 'recommendation_block'], data_size),
    'hour_sin': np.sin(2 * np.pi * np.random.uniform(0, 24, data_size) / 24),
    'hour_cos': np.cos(2 * np.pi * np.random.uniform(0, 24, data_size) / 24),
    'payload_text': queries
})

# Целевая переменная: 1 (позитивная реакция), 0 (негативная)
# Зависит от dwell_time и ctr
df['target'] = ((df['dwell_time'] > 15) & (df['session_ctr'] > 0.3)).astype(int)

print("2. Инициализация E5 и векторизация текста (используется RTX 4060)...")
# Модель автоматически подхватит вашу RTX 4060 через CUDA
model_e5 = SentenceTransformer('intfloat/multilingual-e5-small', device='cuda')

start_time = time.time()
# Добавляем префикс "query: " как того требует спецификация E5
embeddings = model_e5.encode(["query: " + t for t in df['payload_text'].tolist()], convert_to_numpy=True)
print(f"Векторизация завершена за {time.time() - start_time:.2f} сек.")

# Объединяем табличные признаки и эмбеддинги
X_numeric = df[['session_ctr', 'dwell_time', 'hour_sin', 'hour_cos']].values
X_combined = np.hstack((X_numeric, embeddings))
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)

print("3. Обучение модели CatBoost...")
# Используем GPU для ускорения обучения
clf = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.1,
    loss_function='Logloss',
    task_type='GPU', # Ваша RTX 4060 будет задействована здесь
    verbose=100
)

clf.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

print("4. Сохранение модели для Go...")
clf.save_model('reaction_model.cbm', format='cbm')
print("Успешно! Модель сохранена как reaction_model.cbm")