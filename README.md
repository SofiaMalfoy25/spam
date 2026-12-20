## Discord spam classifier
Классификация сообщений Discord: поиск игроков (0) vs флуд (1).

## Что внутри
- `labeling.ipynb` — чистка и разметка: нижний регистр, замена URL и упоминаний на маркеры, удаление дублей.
- `eda_text_messages_final.ipynb` — анализ датасета: длина сообщений, символы, дисбаланс классов, выбросы.
- `baseline_tfidf_ngrams_v6.ipynb` — модель на векторизации TF-IDF с n-граммами и метрики.
- `train_models.py` — скрипт для обучения моделей.
- `requirements.txt` — зависимости.

## Как запустить
1. Установить зависимости: `pip install -r requirements.txt`.
2. Запускать ноутбуки по порядку: `labeling` → `EDA` → `baseline`.
