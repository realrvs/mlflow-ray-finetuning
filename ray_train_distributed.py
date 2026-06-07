import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import ray
from ray.train import Checkpoint, ScalingConfig
from ray.train.torch import TorchTrainer
from ray.air.integrations.mlflow import setup_mlflow

import mlflow
from config import Config
from model import TextClassifier, get_tokenizer
from data.prepare_data import TextClassificationDataset


def train_func_per_worker():
    """Функция, выполняемая на каждом Ray worker'е"""
    
    # Настройка MLflow
    setup_mlflow(
        tracking_uri=Config.MLFLOW_TRACKING_URI,
        experiment_name=Config.MLFLOW_EXPERIMENT_NAME,
        run_name="ray_train_distributed"
    )
    
    from ray.train import get_context
    context = get_context()
    config = context.get_config()
    
    device = torch.device(f"cuda:{context.get_local_rank()}" if torch.cuda.is_available() else "cpu")
    world_size = context.get_world_size()
    
    # Загрузка данных с DistributedSampler
    tokenizer = get_tokenizer(Config.MODEL_NAME)
    dataset = TextClassificationDataset("train", tokenizer, Config.MAX_SEQ_LENGTH)
    
    sampler = DistributedSampler(
        dataset, 
        num_replicas=world_size, 
        rank=context.get_world_rank(),
        shuffle=True
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config["batch_size"], 
        sampler=sampler
    )
    
    # Модель
    model = TextClassifier(Config.MODEL_NAME, dropout=config.get("dropout", 0.1)).to(device)
    model = nn.parallel.DistributedDataParallel(model)
    
    optimizer = AdamW(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()
    
    # Обучение
    for epoch in range(config["epochs"]):
        model.train()
        sampler.set_epoch(epoch)
        
        running_loss = 0.0
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_loss = running_loss / len(dataloader)
        
        # Сохранение чекпоинта
        checkpoint = Checkpoint.from_dict({
            "epoch": epoch,
            "model_state": model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        })
        
        from ray.train import report
        report(
            metrics={"loss": avg_loss, "epoch": epoch},
            checkpoint=checkpoint
        )


def run_ray_train():
    """Запуск распределённого обучения"""
    
    ray.init(
        address=Config.RAY_ADDRESS,
        num_cpus=Config.RAY_NUM_CPUS,
        num_gpus=Config.RAY_NUM_GPUS,
        ignore_reinit_error=True
    )
    
    # Конфигурация обучения
    train_config = {
        "lr": Config.LEARNING_RATE,
        "batch_size": Config.BATCH_SIZE,
        "dropout": 0.1,
        "epochs": Config.EPOCHS,
    }
    
    # Настройка Trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_func_per_worker,
        train_loop_config=train_config,
        scaling_config=ScalingConfig(
            num_workers=Config.RAY_NUM_CPUS,
            use_gpu=Config.RAY_NUM_GPUS > 0,
        ),
    )
    
    print("\n" + "=" * 50)
    print("🚀 ЗАПУСК РАСПРЕДЕЛЁННОГО ОБУЧЕНИЯ (Ray Train)")
    print("=" * 50)
    print(f"Workers: {Config.RAY_NUM_CPUS}")
    print(f"GPUs per worker: {Config.RAY_NUM_GPUS}")
    
    # Запуск
    result = trainer.fit()
    
    print("\n" + "=" * 50)
    print("✅ РАСПРЕДЕЛЁННОЕ ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 50)
    print(f"Metrics: {result.metrics}")
    print(f"Checkpoint: {result.checkpoint}")
    print(f"\n📊 Результаты в MLflow: {Config.MLFLOW_TRACKING_URI}")
    
    ray.shutdown()
    return result


if __name__ == "__main__":
    run_ray_train()