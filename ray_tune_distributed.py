import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

import ray
from ray import tune, train
from ray.tune.schedulers import ASHAScheduler
from ray.air.integrations.mlflow import MLflowLoggerCallback

import mlflow
from config import Config
from model import TextClassifier, get_tokenizer
from data.prepare_data import TextClassificationDataset


def train_model_tune(config):
    """Функция обучения для Ray Tune"""
    
    # Инициализация MLflow внутри Ray worker
    mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Загрузка данных
    tokenizer = get_tokenizer(Config.MODEL_NAME)
    
    # Используем подвыборку для ускорения
    train_dataset = TextClassificationDataset("train", tokenizer, Config.MAX_SEQ_LENGTH)
    val_dataset = TextClassificationDataset("test", tokenizer, Config.MAX_SEQ_LENGTH)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["batch_size"], 
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["batch_size"], 
        shuffle=False
    )
    
    # Модель
    model = TextClassifier(
        Config.MODEL_NAME,
        dropout=config.get("dropout", 0.1)
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()
    
    # Обучение
    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0
        
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # Валидация
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                
                outputs = model(input_ids, attention_mask)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        avg_loss = running_loss / len(train_loader)
        
        # Отчёт Ray Tune
        train.report({"loss": avg_loss, "accuracy": accuracy})


def run_ray_tune():
    """Запуск распределённого подбора гиперпараметров"""
    
    # Инициализация Ray
    ray.init(
        address=Config.RAY_ADDRESS,
        num_cpus=Config.RAY_NUM_CPUS,
        num_gpus=Config.RAY_NUM_GPUS,
        ignore_reinit_error=True
    )
    
    # Настройка MLflow
    mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
    
    # Пространство поиска гиперпараметров
    search_space = {
        "lr": tune.loguniform(1e-5, 5e-4),
        "batch_size": tune.choice([16, 32, 64]),
        "dropout": tune.uniform(0.1, 0.5),
        "epochs": 3  # Фиксировано для учебных целей
    }
    
    with mlflow.start_run(run_name="ray_tune_distributed"):
        # Настройка Tuner
        tuner = tune.Tuner(
            train_model_tune,
            param_space=search_space,
            tune_config=tune.TuneConfig(
                num_samples=Config.TUNE_NUM_SAMPLES,
                scheduler=ASHAScheduler(metric="accuracy", mode="max"),
            ),
            run_config=train.RunConfig(
                name="imdb_tuning",
                storage_path=str(Config.RESULTS_DIR / "ray_tune_results"),
                callbacks=[
                    MLflowLoggerCallback(
                        tracking_uri=Config.MLFLOW_TRACKING_URI,
                        experiment_name=Config.MLFLOW_EXPERIMENT_NAME,
                        save_artifacts=True,
                    )
                ],
            ),
        )
        
        # Запуск
        results = tuner.fit()
        
        # Анализ результатов
        best_result = results.get_best_result(metric="accuracy", mode="max")
        
        print("\n" + "=" * 50)
        print("🏆 ЛУЧШИЕ ГИПЕРПАРАМЕТРЫ (Ray Tune + MLflow)")
        print("=" * 50)
        print(f"Accuracy: {best_result.metrics['accuracy']:.4f}")
        print(f"Config: {best_result.config}")
        
        # Логирование лучших параметров
        mlflow.log_params(best_result.config)
        mlflow.log_metrics({"best_accuracy": best_result.metrics["accuracy"]})
        
        print(f"\n✅ Результаты сохранены в MLflow: {Config.MLFLOW_TRACKING_URI}")
    
    ray.shutdown()
    return results


if __name__ == "__main__":
    run_ray_tune()