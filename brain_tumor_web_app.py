import os
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from skimage import io, color, feature
import matplotlib.pyplot as plt
import shap

# ================================
# 1. Flask App Setup
# ================================
app = Flask(__name__)

# ================================
# 2. Dataset and Model Preparation
# ================================
DATA_PATH = r"C:\brain_tumor\data.csv"

print(f"🔍 Loading data from: {DATA_PATH}")
data = pd.read_csv(DATA_PATH)
print(f"✅ Data loaded successfully! Shape: {data.shape}")

X = data[['shape_feature', 'texture_feature', 'intensity_feature']]
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n📊 Model Performance Metrics:")
print(report)
print(f"Accuracy: {acc:.3f}, F1 Score: {f1:.3f}")

# SHAP explainer for model
explainer = shap.TreeExplainer(model)

# ================================
# 3. Radiomic Feature Extraction
# ================================
def extract_radiomic_features(image_path):
    image = io.imread(image_path, as_gray=True)
    image = (image * 255).astype(np.uint8)

    glcm = feature.graycomatrix(image, distances=[1], angles=[0], symmetric=True, normed=True)

    contrast = feature.graycoprops(glcm, 'contrast')[0, 0]
    energy = feature.graycoprops(glcm, 'energy')[0, 0]
    homogeneity = feature.graycoprops(glcm, 'homogeneity')[0, 0]

    # ⚠️ Keep feature names same as training columns
    shape_feature = contrast
    texture_feature = energy
    intensity_feature = homogeneity

    return pd.DataFrame([{
        'shape_feature': shape_feature,
        'texture_feature': texture_feature,
        'intensity_feature': intensity_feature
    }])

# ================================
# 4. Flask Web Interface
# ================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>🧠 Brain Tumor Classification</title>
    <style>
        body { font-family: Arial; background: #f4f4f4; text-align: center; padding: 30px; }
        .container { background: white; padding: 20px; border-radius: 10px; width: 600px; margin: auto; box-shadow: 0 0 10px gray; }
        img { width: 300px; border-radius: 10px; margin-top: 15px; }
        h2 { color: #2E86C1; }
    </style>
</head>
<body>
    <div class="container">
        <h2>🧠 Brain Tumor Classification using Radiomic Features + Explainable AI</h2>
        <form method="POST" enctype="multipart/form-data">
            <input type="file" name="file" accept="image/*" required>
            <br><br>
            <input type="submit" value="Predict" style="padding:10px 20px;">
        </form>

        {% if result %}
            <h3>Prediction: {{ result }}</h3>
            <img src="{{ image_path }}" alt="Uploaded MRI Image">
            <h4>Model Accuracy: {{ accuracy }}</h4>
            <h4>F1 Score: {{ f1 }}</h4>
            <p>SHAP explainability plot below:</p>
            <img src="/static/shap_plot.png" alt="SHAP Plot">
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_path = None

    if request.method == "POST":
        file = request.files['file']
        if file:
            filepath = os.path.join("static", file.filename)
            file.save(filepath)
            image_path = "/" + filepath

            # Extract radiomic features
            X_input = extract_radiomic_features(filepath)

            # Predict tumor / no tumor
            pred = model.predict(X_input)[0]
            result = "Tumor Detected 🧩" if pred == 1 else "No Tumor ✅"

            # SHAP explanation
            shap_values = explainer.shap_values(X_input)

            plt.clf()
            if isinstance(shap_values, list):
                shap.summary_plot(shap_values[0], X_input, show=False)
            else:
                shap.summary_plot(shap_values, X_input, show=False)
            plt.tight_layout()
            plt.savefig("static/shap_plot.png", bbox_inches="tight")

            return render_template_string(HTML_TEMPLATE,
                                          result=result,
                                          image_path=image_path,
                                          accuracy=f"{acc:.3f}",
                                          f1=f"{f1:.3f}")

    return render_template_string(HTML_TEMPLATE, result=result)

# ================================
# 5. Run Flask App
# ================================
if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(debug=True)
