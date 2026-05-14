from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = fetch_california_housing()

# Features (inputs)
X = data.data

# Target (house prices)
y = data.target

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")