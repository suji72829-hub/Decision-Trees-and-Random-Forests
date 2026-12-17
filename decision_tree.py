import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Heart.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Display feature and target shapes
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)

# Train model
dt_model.fit(X_train, y_train)

# Make predictions
dt_predictions = dt_model.predict(X_test)

# Evaluate model
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nDecision Tree Accuracy:", dt_accuracy)
print("\nClassification Report:")
print(classification_report(y_test, dt_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_predictions))
# Check overfitting
train_accuracy = dt_model.score(X_train, y_train)
test_accuracy = dt_model.score(X_test, y_test)

print("\nOverfitting Analysis:")
print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

# Train Decision Tree with controlled depth
dt_limited = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

dt_limited.fit(X_train, y_train)

limited_predictions = dt_limited.predict(X_test)

limited_accuracy = accuracy_score(y_test, limited_predictions)

print("\nLimited Decision Tree Accuracy:", limited_accuracy)
from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Evaluate model
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRandom Forest Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))
# Compare model accuracy
models = ["Decision Tree", "Random Forest"]
accuracies = [dt_accuracy, rf_accuracy]

print("\nModel Comparison:")
for model, accuracy in zip(models, accuracies):
    print(f"{model}: {accuracy * 100:.2f}%")

# Plot comparison
plt.figure(figsize=(7, 5))
plt.bar(models, accuracies)
plt.title("Decision Tree vs Random Forest Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0, 1.1)

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.02, f"{value * 100:.2f}%", ha="center")

plt.savefig("model_comparison.png")
plt.show()
# Get feature importance
importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance
)

plt.title("Random Forest Feature Importance")
plt.savefig("feature_importance.png")
plt.show()
from sklearn.model_selection import cross_val_score

# Decision Tree Cross-Validation
dt_scores = cross_val_score(
    dt_model, X, y, cv=5, scoring="accuracy"
)

# Random Forest Cross-Validation
rf_scores = cross_val_score(
    rf_model, X, y, cv=5, scoring="accuracy"
)

print("\nDecision Tree Cross-Validation Scores:")
print(dt_scores)
print("Mean Accuracy:", dt_scores.mean())

print("\nRandom Forest Cross-Validation Scores:")
print(rf_scores)
print("Mean Accuracy:", rf_scores.mean())
from sklearn.tree import plot_tree

plt.figure(figsize=(20, 10))

plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Visualization")
plt.savefig("decision_tree.png")
plt.show()
import joblib

# Save Decision Tree model
joblib.dump(dt_model, "decision_tree_model.pkl")

# Save Random Forest model
joblib.dump(rf_model, "random_forest_model.pkl")

print("\nModels saved successfully!")