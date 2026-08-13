import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("iris_dataset.csv")

# Display first 5 rows
print("Dataset:")
print(data.head())

# Separate features and target
X = data[[
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]]

y = data["species"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create classifier
model = DecisionTreeClassifier(random_state=42)

# Train the classifier
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nPredictions:")
print(y_pred)

print("\nActual Values:")
print(y_test.values)

print("\nAccuracy:", accuracy * 100, "%")