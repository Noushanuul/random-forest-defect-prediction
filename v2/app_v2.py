from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("model_v2.joblib")

with open("features_v2.txt") as f:
    feature_order = [line.strip() for line in f.readlines()]

@app.route("/health")
def health():
    return jsonify({"status": "ok", "version": "v2"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = [data[col] for col in feature_order]
    prediction = model.predict([features])[0]
    return jsonify({"prediction": int(prediction)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
