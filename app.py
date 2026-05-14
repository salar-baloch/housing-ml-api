from flask import Flask, request, jsonify
import pickle
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Home route
@app.route("/")
def home():
    return "Housing Prediction API is Running"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    # Get JSON data
    data = request.get_json()

    # Convert input into numpy array
    features = np.array(data["features"]).reshape(1, -1)

    # Predict
    prediction = model.predict(features)

    # Return result
    return jsonify({
        "predicted_price": prediction[0]
    })

# Run app
if __name__ == "__main__":
    app.run(debug=True)