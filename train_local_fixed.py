cat > train_local_fixed.py << 'EOF'
import os
import numpy as np
from sklearn.datasets import make_classification

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

# --- Конфигурация ---
MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
EPOCHS = 2  # уменьшим для быстрого теста
MAX_SEQ_LENGTH = 128
NUM_LABELS = 2
MLFLOW_TRACKING_URI = "http://localhost:5000"
MLFLOW_EXPERIMENT_NAME = "ray_distributed_finetuning"

print("📊 Загрузка токенизатора...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# --- Генерация синтетических данных ---
print("🔄 Генерация синтетических текстов...")
texts = [
    "This movie was absolutely fantastic and I loved every minute of it.",
    "Terrible film, waste of time and money.",
    "Great acting and wonderful storyline.",
    "Boring and predictable plot.",
    "I would recommend this to everyone.",
    "Complete disaster, avoid at all costs.",
    "Amazing cinematography and brilliant performances.",
    "Disappointing and overrated.",
    "A masterpiece of modern cinema.",
    "Not worth watching, very dull.",
] * 500  # повторяем для создания 5000 примеров

labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 500

# Разделение на train/test
split = int(0.8 * len(texts))
train_texts, test_texts = texts[:split], texts[split:]
train_labels, test_labels = labels[:split], labels[split:]

print(f"✅ Train: {len(train_texts)} примеров, Test: {len(test_texts)} примеров")

# --- Токенизация ---
def tokenize_texts(texts, labels, max_length=MAX_SEQ_LENGTH):
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )
    return TensorDataset(encodings['input_ids'], encodings['attention_mask'], torch.tensor(labels))

train_dataset = tokenize_texts(train_texts, train_labels)
test_dataset = tokenize_texts(test_texts, test_labels)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# --- Модель и обучение ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"💻 Используется устройство: {device}")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

with mlflow.start_run():
    mlflow.log_params({
        "dataset": "synthetic",
        "model": MODEL_NAME,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "num_examples": len(train_texts)
    })
    
    for epoch in range(EPOCHS):
        print(f"\n🚀 Epoch {epoch+1}/{EPOCHS}")
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc="Training"):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Валидация
        model.eval()
        correct = 0
        total = 0
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Validation"):
                input_ids, attention_mask, labels = [x.to(device) for x in batch]
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        
        print(f"📊 Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.4f}")
        mlflow.log_metrics({
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "accuracy": accuracy
        }, step=epoch)

print("\n🎉 Обучение успешно завершено!")
EOF

# Запуск
PYTHONUNBUFFERED=1 python train_local_fixed.py 2>&1 | tee training.log