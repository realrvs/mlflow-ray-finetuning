import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

import mlflow
from config import Config
from model import TextClassifier, get_tokenizer
from data.prepare_data import get_dataloaders


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    # Настройка MLflow
    mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Загрузка токенизатора и данных
    tokenizer = get_tokenizer(Config.MODEL_NAME)
    train_loader, test_loader = get_dataloaders(tokenizer, Config.BATCH_SIZE)
    
    with mlflow.start_run(run_name="local_training"):
        # Логирование параметров
        mlflow.log_params({
            "model_name": Config.MODEL_NAME,
            "batch_size": Config.BATCH_SIZE,
            "learning_rate": Config.LEARNING_RATE,
            "epochs": Config.EPOCHS,
            "max_seq_length": Config.MAX_SEQ_LENGTH
        })
        
        # Инициализация модели
        model = TextClassifier(Config.MODEL_NAME)
        model.to(device)
        
        optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()
        
        # Обучение
        for epoch in range(Config.EPOCHS):
            print(f"\nEpoch {epoch + 1}/{Config.EPOCHS}")
            
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = evaluate(model, test_loader, criterion, device)
            
            # Логирование метрик в MLflow
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc
            }, step=epoch)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Сохранение модели
        mlflow.pytorch.log_model(model, "model")
        
        print(f"\n✅ Experiment logged to: {Config.MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()