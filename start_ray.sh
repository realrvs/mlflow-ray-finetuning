#!/bin/bash

# Запуск Ray head node
echo "🚀 Запуск Ray head node..."
ray start --head --dashboard-host 0.0.0.0 --port 6379

# Для запуска worker нод (на других машинах или в контейнерах):
# ray start --address='<head-node-ip>:6379'

echo "✅ Ray запущен"
echo "   Dashboard: http://localhost:8265"