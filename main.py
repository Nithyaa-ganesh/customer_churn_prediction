# ================================
# CUSTOMER CHURN MODEL TRAINER
# ================================
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ===========================================
# 1️⃣ LOAD DATASET
# ===========================================
data_path = os.path.join("data", "churn.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at {data_path}")

df = pd.read_csv(data_path)
print(f"✅ Dataset loaded! Shape: {df.shape}")

# ===========================================
# 2️⃣ CLEAN DATA
# ===========================================
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# Drop unnecessary ID column
df = df.drop(columns=["customerID"], errors="ignore")

# ===========================================
# 3️⃣ ENCODE CATEGORICAL VARIABLES
# ===========================================
encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ===========================================
# 4️⃣ FEATURES & TARGET
# ===========================================
if "Churn" not in df.columns:
    raise KeyError("⚠️ Dataset must contain a 'Churn' column.")

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ===========================================
# 5️⃣ TRAIN-TEST SPLIT & SCALING
# ===========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===========================================
# 6️⃣ TRAIN MODEL
# ===========================================
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train)

# ===========================================
# 7️⃣ EVALUATION
# ===========================================
y_pred = rf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ===========================================
# 8️⃣ SAVE ARTIFACTS
# ===========================================
model_dir = "model"
os.makedirs(model_dir, exist_ok=True)

joblib.dump(rf, f"{model_dir}/churn_model.pkl")
joblib.dump(scaler, f"{model_dir}/scaler.pkl")
joblib.dump(encoders, f"{model_dir}/label_encoders.pkl")
joblib.dump(X.columns.tolist(), f"{model_dir}/feature_names.pkl")

print(f"\n📁 Saved model files in '{model_dir}/'")

# ===========================================
# 9️⃣ TEST RELOAD
# ===========================================
try:
    model = joblib.load(f"{model_dir}/churn_model.pkl")
    print("✅ Model reload successful.")
except Exception as e:
    print("❌ Reload failed:", e)
