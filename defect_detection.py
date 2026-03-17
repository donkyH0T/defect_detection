import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

#https://www.kaggle.com/datasets/uciml/faulty-steel-plates

# Загрузка данных
df = pd.read_csv('steel_plates_faults.csv')

# Список целевых столбцов
target_cols = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains', 'Dirtiness', 'Bumps', 'Other_Faults']

# Преобразуем 7 бинарных в одну многоклассовую цель (каждый дефект — один класс)
df['Fault_Type'] = df[target_cols].idxmax(axis=1)

# Признаки и цель
X = df.drop(columns=target_cols + ['Fault_Type'])
y = df['Fault_Type']

# Разделение на train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded  = le.transform(y_test)

model = XGBClassifier(
    n_estimators=1200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    eval_metric='mlogloss',
    n_jobs=-1
)

model.fit(X_train, y_train_encoded)

# Предсказания
y_pred_encoded = model.predict(X_test)
y_pred = le.inverse_transform(y_pred_encoded)

# Результаты
accuracy = accuracy_score(y_test, y_pred)
print(f"Точность (Accuracy): {accuracy:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Матрица ошибок
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Матрица ошибок (Confusion Matrix)')
plt.xlabel('Предсказанный класс')
plt.ylabel('Реальный класс')
plt.show()

# Важность признаков (топ-10)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nТоп-10 важных признаков:")
print(importances.head(10))