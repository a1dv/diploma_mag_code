package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
)

type FeatureVector struct {
	SessionCTR    float32
	DwellTime     float32
	HourSin       float32
	HourCos       float32
	TextEmbedding []float32
}

func (fv *FeatureVector) Flatten() []float32 {
	res := make([]float32, 0, 4+len(fv.TextEmbedding))
	res = append(res, fv.SessionCTR, fv.DwellTime, fv.HourSin, fv.HourCos)
	res = append(res, fv.TextEmbedding...)
	return res
}

// Структуры для работы с Python API
type EmbedRequest struct {
	Text string `json:"text"`
}

type EmbedResponse struct {
	Embedding []float32 `json:"embedding"`
}

// getEmbeddingFromAPI отправляет текст в Python-сервер и возвращает вектор E5
func getEmbeddingFromAPI(text string) ([]float32, error) {
	reqBody, err := json.Marshal(EmbedRequest{Text: text})
	if err != nil {
		return nil, err
	}

	resp, err := http.Post("http://127.0.0.1:8000/embed", "application/json", bytes.NewBuffer(reqBody))
	if err != nil {
		return nil, fmt.Errorf("ошибка подключения к API (убедитесь, что Python-сервер запущен): %v", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var embedResp EmbedResponse
	if err := json.Unmarshal(body, &embedResp); err != nil {
		return nil, fmt.Errorf("ошибка парсинга ответа API: %v", err)
	}

	return embedResp.Embedding, nil
}

func main() {
	fmt.Println("Инициализация микросервиса оценки реакций...")

	model, err := LoadCatBoostModel("reaction_model.cbm")
	if err != nil {
		log.Fatalf("%v", err)
	}
	defer model.Close()

	// 1. Текст, который мы хотим проанализировать
	payloadText := "Как настроить масштабирование базы данных"
	fmt.Printf("Получение семантического вектора E5 для текста: \"%s\"...\n", payloadText)

	// 2. Вызов реального API вместо генератора случайных чисел
	embedding, err := getEmbeddingFromAPI(payloadText)
	if err != nil {
		log.Fatalf("%v", err)
	}

	if len(embedding) != 384 {
		log.Fatalf("Ожидалась размерность эмбеддинга 384, получено: %d", len(embedding))
	}
	fmt.Println("Вектор успешно получен!")

	// 3. Формирование вектора признаков сессии
	event := FeatureVector{
		SessionCTR:    0.85,   // Высокая кликабельность
		DwellTime:     120.5,  // Долгое удержание внимания
		HourSin:       0.5,
		HourCos:       0.86,
		TextEmbedding: embedding,
	}

	features := event.Flatten()

	// 4. Инференс
	score, err := model.Predict(features)
	if err != nil {
		log.Fatalf("Ошибка предсказания: %v", err)
	}

	isPositive := score > 0.0

	fmt.Printf("\n--- Результаты анализа сессии ---\n")
	fmt.Printf("Количество обработанных признаков: %d\n", len(features))
	fmt.Printf("Raw Prediction Score: %f\n", score)

	if isPositive {
		fmt.Println("✅ Классификация реакции: ПОЛОЖИТЕЛЬНАЯ (Пользователь удовлетворен выдачей)")
	} else {
		fmt.Println("❌ Классификация реакции: ОТРИЦАТЕЛЬНАЯ (Фрустрация / Нерелевантный контент)")
	}
}