package main

/*
#cgo LDFLAGS: -L. -lcatboostmodel
#include <stdlib.h>
#include <stdbool.h>
#include "c_api.h"
*/
import "C"
import (
	"errors"
	"unsafe"
)

// CatBoostModel хранит указатель на загруженную модель
type CatBoostModel struct {
	handle unsafe.Pointer 
}

// LoadCatBoostModel загружает модель из .cbm файла
func LoadCatBoostModel(path string) (*CatBoostModel, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	cHandle := C.ModelCalcerCreate()
	
	if !C.LoadFullModelFromFile(cHandle, cPath) {
		return nil, errors.New("ошибка загрузки модели: проверь путь к файлу reaction_model.cbm")
	}

	return &CatBoostModel{handle: unsafe.Pointer(cHandle)}, nil
}

// Predict вычисляет вероятность
func (m *CatBoostModel) Predict(features []float32) (float64, error) {
	var result C.double
	cFeatures := (*C.float)(unsafe.Pointer(&features[0]))

	success := C.CalcModelPredictionSingle(
		m.handle, 
		cFeatures, C.size_t(len(features)),
		nil, 0,
		&result, 1,
	)

	if !success {
		return 0, errors.New("внутренняя ошибка вычисления предсказания CatBoost")
	}

	return float64(result), nil
}

// Close оставлен пустым для обхода бага деструктора catboostmodel.dll на Windows.
// Память будет автоматически освобождена операционной системой при завершении процесса.
func (m *CatBoostModel) Close() {
	m.handle = nil
}