import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
import numpy as np

# Инициализация приложения
app = FastAPI(
    title="Предиктивная оценка реакций",
    description="Универсальный API для классификации пользовательского опыта на базе E5 и CatBoost",
    version="1.0.0"
)

# Глобальные переменные для хранения моделей в памяти
model_e5 = None
catboost_model = None

# Структура входящего запроса (соответствует нашему логу событий)
class ActionLogRequest(BaseModel):
    session_ctr: float = Field(..., description="Коэффициент кликабельности в сессии (0.0 - 1.0)", example=0.65)
    dwell_time: float = Field(..., description="Время удержания внимания в секундах", example=45.2)
    interface_type: str = Field(..., description="Тип виджета/интерфейса", example="recommendation_feed")
    hour_sin: float = Field(..., description="Синус часа", example=0.5)
    hour_cos: float = Field(..., description="Косинус часа", example=0.86)
    payload_text: str = Field(..., description="Текстовый интент (запрос или заголовок контента)", example="Как настроить API на Python")

# Структура ответа
class ReactionResponse(BaseModel):
    is_positive: bool
    probability: float
    latency_ms: int
    interpretation: str

@app.on_event("startup")
async def load_models():
    """Загрузка моделей в оперативную память при старте сервера"""
    global model_e5, catboost_model
    print("Загрузка модели E5 (multilingual-e5-small)...")
    # Используем CPU или Metal (MPS) на Mac, если доступно
    model_e5 = SentenceTransformer('intfloat/multilingual-e5-small')
    
    print("Загрузка модели CatBoost...")
    catboost_model = CatBoostClassifier()
    try:
        catboost_model.load_model('reaction_model.cbm')
    except Exception as e:
        print(f"ВНИМАНИЕ: Ошибка загрузки CatBoost. Убедитесь, что файл reaction_model.cbm существует. Ошибка: {e}")

@app.post("/evaluate", response_model=ReactionResponse, tags=["Предиктивный анализ"])
async def evaluate_reaction(request: ActionLogRequest):
    """
    Эндпоинт для оценки текущей сессии взаимодействия.
    Принимает метаданные и текст, возвращает вероятность удовлетворенности.
    """
    if catboost_model is None or model_e5 is None:
        raise HTTPException(status_code=503, detail="Модели не загружены")

    start_time = time.time()

    try:
        # 1. Извлечение семантического вектора E5
        # Для E5 обязательно добавляем префикс "query: "
        text_input = f"query: {request.payload_text}"
        embedding = model_e5.encode([text_input], convert_to_numpy=True)[0]

        # 2. Формирование плоского вектора признаков
        numeric_features = [
            request.session_ctr,
            request.dwell_time,
            request.hour_sin,
            request.hour_cos
        ]
        
        # Объединяем числа и 384 координаты вектора
        full_features = np.concatenate((numeric_features, embedding))

        # 3. Инференс CatBoost
        # Получаем вероятность принадлежности к классу 1 (позитивная реакция)
        probabilities = catboost_model.predict_proba([full_features])[0]
        positive_prob = float(probabilities[1])

        # 4. Интерпретация результата
        is_positive = positive_prob > 0.5
        
        if is_positive:
            interpretation = "Успешное взаимодействие: паттерны указывают на релевантность контента."
        else:
            interpretation = "Фрустрация: зафиксированы признаки семантического тупика или деструктивного скроллинга."

        latency = int((time.time() - start_time) * 1000)

        return ReactionResponse(
            is_positive=is_positive,
            probability=round(positive_prob, 4),
            latency_ms=latency,
            interpretation=interpretation
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")

class EmbedRequest(BaseModel):
    text: str = Field(..., description="Текст для векторизации")

@app.post("/embed", tags=["Векторизация"])
async def get_embedding(request: EmbedRequest):
    """
    Эндпоинт только для извлечения семантического вектора E5.
    Используется Go-микросервисом.
    """
    if model_e5 is None:
        raise HTTPException(status_code=503, detail="Модель E5 не загружена")
    
    # Обязательный префикс для модели E5
    text_input = f"query: {request.text}"
    embedding = model_e5.encode([text_input], convert_to_numpy=True)[0]
    
    return {"embedding": embedding.tolist()}
    
async def root():
    return {"message": "API Предиктивной оценки работает. Перейдите на /docs для тестирования."}