# Import libraries 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.datasets import load_iris

# Loads Iris dataset 
iris = load_iris()

# Convert dataset into dataframe 
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names)

# Add flower species column 
df["species"] = [iris.target_names[i] for i in iris.target]

# Display first five records
print("\n--- First Five Records---")
print(df.head())

# Display dataset information
print("\n--- Dataset Information---")

# Dispaly statistical summary
print("\n--- Statistical Summary---")
print(df.describe())

# Check Misssing Value 
print("\n--- Missing Value---")
print(df.isnull().sum())

# Count flower species 
print("\n--- Species Count---")
print(df["species"].value_counts())

# ----- DATA VISUALIZATION -----

# 1. Species Count Graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="species")
plt.title("Iris Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")
plt.savefig("output/species_count.png")
plt.show()

# 2. Scatter Plot
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species",
    s=80
)
plt.title("Petal Length vs Petal Width")
plt.savefig("output/petal_scatter.png")
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.drop(columns=["species"]).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Feature Correlation Heatmap")
plt.savefig("output/correlation_heatmap.png")
plt.show()

print("All graphs created successfully!")

# ----- MACHINE LEARNING MODEL TRAINING -----

# Separate features and target
X = df.drop(columns=["species"])
y = df["species"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n----- MODEL ACCURACY -----")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n----- CLASSIFICATION REPORT -----")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.savefig("output/confusion_matrix.png")
plt.show()

print("Model training completed successfully!")