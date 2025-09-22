import pickle
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# Load your trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    sepal_len = float(request.form.get("sepal_length"))
    sepal_width = float(request.form.get("sepal_width"))
    petal_len = float(request.form.get("petal_length"))
    petal_width = float(request.form.get("petal_width"))

    feature = np.array([[sepal_len, sepal_width, petal_len, petal_width]])
    pred = model.predict(feature)

    prediction_text = f"Prediction class is: {pred[0]}"

    return render_template("index.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
