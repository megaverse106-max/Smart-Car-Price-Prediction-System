"""
utils.py — Shared utilities for data processing and feature engineering.
Used by both train.py (training) and app.py (inference).
"""

import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────

BRANDS = [
    "Toyota", "Honda", "BMW", "Mercedes", "Ford",
    "Hyundai", "Volkswagen", "Audi", "Kia", "Nissan",
    "Chevrolet", "Mazda", "Subaru", "Jeep", "Lexus"
]

MODELS_BY_BRAND = {
    "Toyota":      ["Camry", "Corolla", "RAV4", "Highlander", "Prius"],
    "Honda":       ["Civic", "Accord", "CR-V", "Pilot", "Fit"],
    "BMW":         ["3 Series", "5 Series", "X3", "X5", "7 Series"],
    "Mercedes":    ["C-Class", "E-Class", "GLE", "S-Class", "GLC"],
    "Ford":        ["F-150", "Mustang", "Explorer", "Escape", "Focus"],
    "Hyundai":     ["Elantra", "Tucson", "Santa Fe", "Sonata", "Kona"],
    "Volkswagen":  ["Golf", "Passat", "Tiguan", "Polo", "Jetta"],
    "Audi":        ["A3", "A4", "Q5", "Q7", "A6"],
    "Kia":         ["Sportage", "Sorento", "Soul", "Optima", "Stinger"],
    "Nissan":      ["Altima", "Rogue", "Sentra", "Pathfinder", "Leaf"],
    "Chevrolet":   ["Silverado", "Equinox", "Malibu", "Camaro", "Tahoe"],
    "Mazda":       ["Mazda3", "Mazda6", "CX-5", "CX-9", "MX-5"],
    "Subaru":      ["Outback", "Forester", "Impreza", "Crosstrek", "Legacy"],
    "Jeep":        ["Wrangler", "Cherokee", "Grand Cherokee", "Compass", "Renegade"],
    "Lexus":       ["IS", "ES", "RX", "NX", "GX"],
}

FUEL_TYPES      = ["Petrol", "Diesel", "Hybrid", "Electric"]
TRANSMISSIONS   = ["Manual", "Automatic"]
CURRENT_YEAR    = 2024
MIN_YEAR        = 2005
MAX_YEAR        = 2023


# ── Feature Engineering ───────────────────────────────────────────────────────

def compute_age(year: int) -> int:
    return CURRENT_YEAR - year


def get_all_models() -> list:
    """Return flat list of all car models across brands."""
    all_models = []
    for models in MODELS_BY_BRAND.values():
        all_models.extend(models)
    return sorted(set(all_models))


def preprocess_input(
    brand: str,
    model: str,
    year: int,
    mileage: float,
    fuel_type: str,
    transmission: str,
    engine_cc: int,
) -> pd.DataFrame:
    """
    Convert raw user input into a DataFrame matching the trained model's feature set.
    Returns a single-row DataFrame ready for model.predict().
    """
    age = compute_age(int(year))
    mileage_per_year = float(mileage) / max(age, 1)

    row = {
        "age":              age,
        "mileage":          float(mileage),
        "mileage_per_year": mileage_per_year,
        "engine_cc":        float(engine_cc),
        "brand":            brand,
        "model":            model,
        "fuel_type":        fuel_type,
        "transmission":     transmission,
    }

    return pd.DataFrame([row])


def validate_input(form_data: dict) -> tuple[dict | None, str | None]:
    """
    Validate and parse form data from Flask request.
    Returns (parsed_dict, None) on success or (None, error_message) on failure.
    """
    try:
        brand       = str(form_data.get("brand", "")).strip()
        model       = str(form_data.get("model", "")).strip()
        year        = int(form_data.get("year", 0))
        mileage     = float(form_data.get("mileage", -1))
        fuel_type   = str(form_data.get("fuel_type", "")).strip()
        transmission = str(form_data.get("transmission", "")).strip()
        engine_cc   = int(form_data.get("engine_cc", 0))
    except (ValueError, TypeError):
        return None, "Invalid input: please check all fields are filled correctly."

    if brand not in BRANDS:
        return None, f"Unknown brand: {brand}"
    if fuel_type not in FUEL_TYPES:
        return None, f"Unknown fuel type: {fuel_type}"
    if transmission not in TRANSMISSIONS:
        return None, f"Unknown transmission: {transmission}"
    if not (MIN_YEAR <= year <= MAX_YEAR):
        return None, f"Year must be between {MIN_YEAR} and {MAX_YEAR}."
    if mileage < 0:
        return None, "Mileage must be a non-negative number."
    if not (500 <= engine_cc <= 8000):
        return None, "Engine size must be between 500 and 8000 cc."

    return {
        "brand":        brand,
        "model":        model,
        "year":         year,
        "mileage":      mileage,
        "fuel_type":    fuel_type,
        "transmission": transmission,
        "engine_cc":    engine_cc,
    }, None


def format_price(price: float) -> str:
    """Format predicted price as a readable currency string."""
    price = max(0, price)
    return f"${price:,.0f}"
