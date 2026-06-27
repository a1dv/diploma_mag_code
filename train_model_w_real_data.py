import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
import time

print("1. Загрузка реального датасета с Kaggle...")
# Если файл огромный, загружаем только часть, чтобы не переполнить память и ускорить эмбеддинг
# Замени 'ecommerce_behavior.csv' на реальное имя твоего скачанного файла
df = pd.read_csv('ecommerce_behavior.csv', nrows=200000) 

print("2. Инженерия признаков (Feature Engineering)...")
# 1. Парсинг времени
df['event_time'] = pd.to_datetime(df['event_time'])

# 2. Формирование текстового интента (payload_text)
# Соединяем категорию и бренд. Точки меняем на пробелы (например, 'electronics.smartphone apple')
df['category_code'] = df['category_code'].fillna('unknown_category').astype(str)
df['brand'] = df['brand'].fillna('unknown_brand').astype(str)
df['payload_text'] = df['category_code'].str.replace('.', ' ') + " " + df['brand']

# 3. Тригонометрические признаки времени (для учета суточных циклов активности)
df['hour'] = df['event_time'].dt.hour
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24).astype(np.float32)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24).astype(np.float32)

# 4. Определение целевой переменной (target)
# Считаем 'cart' (добавление в корзину) и 'purchase' (покупку) положительной реакцией (1)
# 'view' (просто просмотр) и 'remove_from_cart' — отрицательной/нейтральной (0)
df['target'] = df['event_type'].isin(['cart', 'purchase']).astype(int)

# 5. Вычисление сессионных метрик: Dwell Time и CTR
print("   Группировка сессий и расчет Dwell Time...")
# Группируем по уникальной сессии пользователя
session_stats = df.groupby('user_session').agg(
    dwell_time=('event_time', lambda x: (x.max() - x.min()).total_seconds()), # Разница между последним и первым кликом
    total_events=('event_type', 'count'),
    positive_events=('target', 'sum')
).reset_index()

# Вычисляем конверсию (CTR) внутри конкретной сессии
session_stats['session_ctr'] = (session_stats['positive_events'] / session_stats['total_events']).astype(np.float32)

# Если сессия состояла из одного клика, время будет 0. Ставим заглушку в 5 секунд.
session_stats['dwell_time'] = session_stats['dwell_time'].replace(0, 5.0).astype(np.float32)

# Джойним вычисленные сессионные метрики обратно к основному датафрейму
df = df.merge(session_stats[['user_session', 'dwell_time', 'session_ctr']], on='user_session')

# Оставляем только нужные колонки, удаляем дубликаты и берем сэмпл для быстрого обучения
final_df = df[['session_ctr', 'dwell_time', 'hour_sin', 'hour_cos', 'payload_text', 'target']].dropna()
final_df = final_df.sample(n=50000, random_state=42) # 50k строк для быстрой работы

print(f"Подготовлено {len(final_df)} чистых записей для обучения.")

# --- СЕМАНТИЧЕСКИЙ АНАЛИЗ ---
print("3. Инициализация E5 и векторизация текста (используется RTX 4060)...")
model_e5 = SentenceTransformer('intfloat/multilingual-e5-small', device='cuda')

start_time = time.time()
# Добавляем префикс 'query: ' согласно требованиям спецификации модели E5
texts_to_encode = ["query: " + str(t) for t in final_df['payload_text'].tolist()]
embeddings = model_e5.encode(texts_to_encode, convert_to_numpy=True, show_progress_bar=True)
print(f"Векторизация завершена за {time.time() - start_time:.2f} сек.")

# --- ОБУЧЕНИЕ МОДЕЛИ ---
print("4. Подготовка матриц и обучение CatBoost...")
X_numeric = final_df[['session_ctr', 'dwell_time', 'hour_sin', 'hour_cos']].values
X_combined = np.hstack((X_numeric, embeddings))
y = final_df['target'].values

X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)

clf = CatBoostClassifier(
    iterations=1000,
    depth=6,
    learning_rate=0.05,
    loss_function='Logloss',
    eval_metric='AUC', # Будем смотреть на метрику ROC-AUC во время обучения
    task_type='GPU',   # Твоя RTX 4060
    verbose=100
)

clf.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# --- СОХРАНЕНИЕ ---
print("5. Сохранение боевой модели...")
clf.save_model('reaction_model.cbm', format='cbm')
print("Успешно! Новая модель reaction_model.cbm готова к работе с Go-сервисом.")