# Titanic Survival Prediction

Полный ML-пайплайн для предсказания выживания пассажиров Титаника.

## Стек

- **Python 3.11+**
- pandas, numpy — обработка данных
- matplotlib, seaborn — визуализация
- scikit-learn — модели, метрики, кросс-валидация

## Быстрый старт

```bash
pip install -r requirements.txt
jupyter notebook titanic_survival.ipynb
```

## Структура пайплайна

| Шаг | Описание |
|-----|----------|
| 1. Загрузка | `sns.load_dataset('titanic')` — 891 пассажир, 15 признаков |
| 2. Очистка | Медиана → age; мода → embarked; удалены deck/cabin |
| 3. EDA | Распределения, выживаемость по полу/классу/возрасту, heatmap |
| 4. Feature Engineering | FamilySize, IsAlone, Title, возрастные группы, log(fare) |
| 5. Модели | LogisticRegression, RandomForest, GradientBoosting |
| 6. Оценка | Accuracy, Precision, Recall, F1, Confusion Matrix |
| 7. Настройка | GridSearchCV (5-fold, scoring=f1) |

## Инженерия признаков

- **FamilySize** = SibSp + Parch + 1
- **IsAlone** — 1, если пассажир без семьи
- **FamilyGroup** — 0 (один), 1 (малая ≤4), 2 (большая)
- **Title** — Mr / Mrs / Master / Rare (из колонки `who`)
- **AgeGroup** — child / teen / adult / middle / senior
- **log_fare** — log1p(fare), устраняет правостороннюю скошенность
- **StandardScaler** — применён к числовым признакам (age, pclass, family_size, log_fare)

## Ключевые выводы

### Факторы выживаемости
- **Пол** — сильнейший предиктор: женщины выживают ~74%, мужчины ~19%
- **Класс** — 1-й класс: ~63%, 2-й: ~47%, 3-й: ~24%
- **Возраст** — дети (до 12) имеют повышенный шанс выживания
- **Семья** — пассажиры с малой семьёй (2–4 чел.) выживают чаще одиночек

### Результаты моделей (test set 20%, random_state=42)

| Модель | Accuracy | Precision | Recall | F1 |
|--------|----------|-----------|--------|----|
| **Logistic Regression** | **0.8380** | **0.8125** | **0.7536** | **0.7820** |
| Gradient Boosting | 0.8101 | 0.7869 | 0.6957 | 0.7385 |
| Random Forest | 0.7877 | 0.7460 | 0.6812 | 0.7121 |

Лучшая модель по CV и F1 — **Logistic Regression** (CV accuracy: 0.8161 ± 0.0293).

#### Classification Report — Logistic Regression (тест)

| Класс | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Погиб | 0.85 | 0.89 | 0.87 | 110 |
| Выжил | 0.81 | 0.75 | 0.78 | 69 |
| **avg** | **0.84** | **0.84** | **0.84** | **179** |

### После GridSearchCV

Лучшие параметры: `C=10, penalty='l2', solver='lbfgs'`

| Метрика | До | После | Δ |
|---------|-----|-------|---|
| Accuracy | 0.8380 | 0.8324 | −0.0056 |
| Precision | 0.8125 | 0.8000 | −0.0125 |
| Recall | 0.7536 | 0.7536 | 0.0000 |
| F1 | 0.7820 | 0.7761 | −0.0058 |

GridSearch не улучшил результат — дефолтная LR уже была близка к оптимуму для этого датасета.

## Сохранённые графики

| Файл | Описание |
|------|----------|
| `eda_distributions.png` | Распределения признаков и выживаемость |
| `correlation_heatmap.png` | Тепловая карта корреляций |
| `feature_engineering.png` | Выживаемость по размеру семьи |
| `cv_comparison.png` | Boxplot кросс-валидации всех моделей |
| `best_model_evaluation.png` | Confusion matrix + feature importance |
| `final_confusion_matrix.png` | Финальная матрица ошибок |
# ds-hw7
