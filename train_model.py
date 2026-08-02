import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# === Example: Dummy Radiomics-like features ===
# Replace this with your real radiomics feature CSV later
data = pd.DataFrame({
    'shape_feature': [0.1, 0.4, 0.3, 0.9, 0.2, 0.8],
    'texture_feature': [0.5, 0.6, 0.2, 0.8, 0.3, 0.9],
    'intensity_feature': [0.3, 0.7, 0.5, 0.8, 0.4, 0.6],
    'label': [0, 0, 1, 1, 0, 1]  # 0 = benign, 1 = malignant
})

X = data[['shape_feature', 'texture_feature', 'intensity_feature']]
y = data['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "model.pkl")
print("🎯 Model saved successfully as model.pkl")
