"""
app.py — Flask Web Application for Car Price Prediction

Routes:
    GET  /         → Homepage with prediction form
    POST /predict  → Returns predicted car price
"""

import os
import sys
import joblib
import numpy as np

from flask import Flask, render_template, request, jsonify

from utils import (
    BRANDS, MODELS_BY_BRAND, FUEL_TYPES, TRANSMISSIONS,
    MIN_YEAR, MAX_YEAR, preprocess_input, validate_input, format_price
)

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoder.pkl")

# ── Auto-train if model not found ─────────────────────────────────────────────

def ensure_model_exists():
    if not os.path.exists(MODEL_PATH):
        print("=" * 55)
        print("  No model found. Running training first...")
        print("=" * 55)
        import train
        train.train()

ensure_model_exists()

# ── Load model ────────────────────────────────────────────────────────────────

print("Loading model...")
pipeline = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully.")

# ── Flask App ─────────────────────────────────────────────────────────────────

app = Flask(__name__)

years_range = list(range(MAX_YEAR, MIN_YEAR - 1, -1))


@app.route("/")
def index():
    """Render the main prediction form."""
    return render_template(
        "index.html",
        brands=BRANDS,
        models_by_brand=MODELS_BY_BRAND,
        fuel_types=FUEL_TYPES,
        transmissions=TRANSMISSIONS,
        years=years_range,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Accept form input, predict price, return result."""

    # Validate input
    parsed, error = validate_input(request.form)
    if error:
        return render_template(
            "index.html",
            brands=BRANDS,
            models_by_brand=MODELS_BY_BRAND,
            fuel_types=FUEL_TYPES,
            transmissions=TRANSMISSIONS,
            years=years_range,
            error=error,
            form_data=request.form,
        )

    # Build feature DataFrame
    features = preprocess_input(
        brand        = parsed["brand"],
        model        = parsed["model"],
        year         = parsed["year"],
        mileage      = parsed["mileage"],
        fuel_type    = parsed["fuel_type"],
        transmission = parsed["transmission"],
        engine_cc    = parsed["engine_cc"],
    )

    # Predict
    raw_price = float(pipeline.predict(features)[0])
    predicted_price = format_price(raw_price)

    # Confidence range (±8%)
    low  = format_price(raw_price * 0.92)
    high = format_price(raw_price * 1.08)

    return render_template(
        "index.html",
        brands=BRANDS,
        models_by_brand=MODELS_BY_BRAND,
        fuel_types=FUEL_TYPES,
        transmissions=TRANSMISSIONS,
        years=years_range,
        predicted_price=predicted_price,
        price_low=low,
        price_high=high,
        form_data=request.form,
    )


@app.route("/api/models/<brand>")
def get_models(brand):
    """AJAX endpoint: return models for a given brand."""
    models = MODELS_BY_BRAND.get(brand, [])
    return jsonify({"models": sorted(models)})


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Car Price Prediction — Flask Web App")
    print("=" * 55)
    print("  Open your browser at: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
