
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load the dataset
data = pd.read_csv("student_data.csv")

print("Student Dataset:")
print(data.head())

# Separate input and output
X = data[["study_hours", "previous_score"]]
y = data["final_score"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Evaluate the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Predict a new student's score
hours = float(input("\nEnter study hours: "))
previous = float(input("Enter previous score: "))

new_student = pd.DataFrame(
    [[hours, previous]],
    columns=["study_hours", "previous_score"]
)

result = model.predict(new_student)

print("\nPredicted Final Score:", round(result[0], 2))
