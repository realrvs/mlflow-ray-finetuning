#!/bin/bash

# Запуск MLflow сервера с PostgreSQL и MinIO
# Требуется предварительно поднять docker-compose

echo "🚀 Запуск MLflow server..."

# Установка переменных окружения
export MLFLOW_TRACKING_URI=http://localhost:5000

# Запуск с использованием локальной файловой системы (простой вариант)
mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri ./results/mlruns \
    --default-artifact-root ./results/artifacts

echo "✅ MLflow server запущен: http://localhost:5000"