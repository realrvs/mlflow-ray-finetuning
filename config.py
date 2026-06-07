import os
from pathlib import Path

class Config:
    # Пути
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    RESULTS_DIR = BASE_DIR / "results"
    
    # MLflow конфигурация
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    MLFLOW_EXPERIMENT_NAME = "ray_distributed_finetuning"
    
    # S3 (MinIO) конфигурация
    S3_ENDPOINT_URL = os.getenv("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
    S3_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "mlflow_user")
    S3_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "mlflow_password")
    
    # Ray конфигурация
    RAY_ADDRESS = os.getenv("RAY_ADDRESS", "auto")  # auto для локального, или "ray://ray-head:10001" для кластера
    RAY_NUM_CPUS = 4
    RAY_NUM_GPUS = 1  # Если есть GPU
    
    # Параметры модели
    MODEL_NAME = "distilbert-base-uncased"  # Лёгкая модель для учебных целей
    DATASET_NAME = "imdb"  # Датасет для классификации текстов
    MAX_SEQ_LENGTH = 256
    BATCH_SIZE = 32
    
    # Параметры обучения
    LEARNING_RATE = 2e-5
    EPOCHS = 3
    
    # Ray Tune параметры
    TUNE_NUM_SAMPLES = 5  # Количество trials для подбора гиперпараметров
    
    # Создание папок
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)