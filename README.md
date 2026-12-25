# Предсказание закрытия кредита (кредитный скоринг)

## Задача
Научить модель предсказывать вероятность закрытия кредита пользователем.
Данные содержат информацию о кредитных договорах и платежах.

## Что делается в ноутбуке

### 1. Загрузка и первичный осмотр
- Чтение `train_data_0.pq` (parquet), ~1.97 млн строк × 61 колонка.

### 2. Очистка
- Удаление дубликатов по `vuid`, `ts`, `topic_final`, `event_final` (в этой версии — по соответствующим полям кредитного датасета).
- Удаление строк с пустыми `fin_country`, `event_final`, `topic_final` (кроме `app_become_active`).
- Приведение временных полей к `datetime`.

### 3. Препроцессинг (Pipeline)
- `enc_col`: 25 колонок `enc_paym_*` сворачиваются в одну через моду (`mode`).
- `ohe_transform`:
  - сохранение `rn` как максимума по `id`;
  - `OneHotEncoder(sparse_output=False, handle_unknown='infrequent_if_exist')`;
  - агрегация по `id` суммированием;
  - merge обратно `rn`.
- `standart`: `StandardScaler` (закомментирован в пайплайне).
- `preproces = Pipeline(steps=[enc_col, ohe_transform])`.

### 4. Моделирование
- Импортированы: `RandomForestClassifier`, `DecisionTreeClassifier`, `LogisticRegression`, `KNeighborsClassifier`, `VotingClassifier`.
- `cross_val_score`, `roc_auc_score`.
