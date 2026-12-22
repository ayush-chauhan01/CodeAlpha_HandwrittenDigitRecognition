import joblib
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Load handwritten digits dataset
digits = load_digits()

X = digits.data
y = digits.target

print("HANDWRITTEN DIGIT RECOGNITION")
print("-" * 40)
print("Total Images:", len(X))
print("Image Size: 8 x 8 pixels")
print("Number of Classes:", len(np.unique(y)))

# Display sample images
fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for ax, image, label in zip(axes.ravel(), digits.images[:10], y[:10]):
    ax.imshow(image, cmap="gray")
    ax.set_title(f"Digit: {label}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_digits.png")
plt.close()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/handwritten_digit_model.pkl"
)

print("Trained model saved successfully!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("-" * 40)
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save classification report
report = classification_report(
    y_test, y_pred, output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    "outputs/classification_report.csv"
)

# Save model accuracy
pd.DataFrame({
    "Metric": ["Accuracy"],
    "Score": [accuracy]
}).to_csv("outputs/model_results.csv", index=False)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=digits.target_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Handwritten Digit Recognition - Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# Save accuracy graph
plt.figure(figsize=(6, 4))
plt.bar(["Random Forest"], [accuracy * 100])
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("outputs/accuracy_graph.png")
plt.close()

# Show sample predictions
print("\nSAMPLE PREDICTIONS")
print("-" * 40)

for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {actual} | Predicted: {predicted}")

# Save sample predictions
pd.DataFrame({
    "Actual Digit": y_test[:10],
    "Predicted Digit": y_pred[:10]
}).to_csv("outputs/sample_predictions.csv", index=False)

print("\nProject executed successfully!")
print("Check the outputs folder for graphs and results.")