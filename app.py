"""Flask demonstration of anonymized dataset group prediction."""
from pathlib import Path
import json
import os
import pickle

import pandas as pd
from flask import Flask, render_template, request, jsonify

from schema import CLASSES, FEATURES

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
# Only load the model created by this project; pickle is not safe for
# untrusted model artifacts.
with (ROOT / "model" / "student_performance_model.pkl").open("rb") as file:
    model = pickle.load(file)
metrics = json.loads((ROOT / "model" / "metrics.json").read_text(encoding="utf-8"))
FIELDS = [("math", "Math score"), ("reading", "Reading score"), ("writing", "Writing score")]


@app.route("/", methods=["GET", "POST"])
def index():
    values = {}
    prediction = None
    error = None
    status = 200
    if request.method == "POST":
        # Validate all inputs on the server as well as in the browser.
        values = {name: request.form.get(name, "") for name, _ in FIELDS}
        try:
            scores = [int(values[name]) for name, _ in FIELDS]
            if not all(0 <= score <= 100 for score in scores):
                raise ValueError("Out of range")
            data = pd.DataFrame([scores], columns=FEATURES)
            label = str(model.predict(data)[0])
            if label not in CLASSES:
                raise RuntimeError("Unexpected model label")
            prediction = label.title()
        except (ValueError, TypeError):
            error = "Enter a whole number from 0 to 100 for each of the three scores."
            status = 400
    return render_template(
        "index.html", fields=FIELDS, values=values, prediction=prediction, error=error,
        accuracy=f"{metrics['test_accuracy']:.1%}",
        baseline=f"{metrics['baseline_test_accuracy']:.1%}"), status


@app.get("/health")
def health():
    return jsonify(status="ok", model=metrics["selected_model"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
