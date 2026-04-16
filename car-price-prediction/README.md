# Car Price Prediction — ML Web App

A complete end-to-end machine learning web application that predicts used car prices based on key features. Built with Python, scikit-learn (Random Forest), and Flask.

---

## Features

- Random Forest Regressor with 300 estimators for high accuracy
- Automatic synthetic dataset generation (1,200 records) if no CSV provided
- Full NLP-style preprocessing: feature engineering, encoding, scaling
- Clean modern Bootstrap 5 web interface
- Dynamic car model dropdown (updates based on selected brand)
- Price confidence range (±8%)
- Model auto-trains on first run — no manual setup needed
- GitHub-ready modular code structure

---

## Project Structure

```
car-price-prediction/
├── dataset/
│   └── car_data.csv        ← Auto-generated on first run
├── model/
│   ├── model.pkl           ← Trained model (auto-generated)
│   └── encoder.pkl         ← Encoder metadata (auto-generated)
├── templates/
│   └── index.html          ← Bootstrap 5 web interface
├── static/
│   ├── style.css           ← Custom styles
│   └── script.js           ← Dynamic dropdowns + UX
├── app.py                  ← Flask web server
├── train.py                ← Model training script
├── utils.py                ← Shared preprocessing utilities
├── requirements.txt        ← Python dependencies
└── README.md
```

---

## Installation & Running in VS Code

### 1. Install Python 3.10+
Download from https://www.python.org/downloads/

### 2. Open project folder in VS Code
```
File → Open Folder → select car-price-prediction/
```

### 3. Create a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. (Optional) Train model manually
```bash
python train.py
```

### 6. Run the app
```bash
python app.py
```

### 7. Open in browser
```
http://127.0.0.1:5000
```

The model trains automatically on first startup if `model/model.pkl` doesn't exist.

---

## Machine Learning Pipeline

### Data
- 1,200 synthetic records with realistic price relationships
- 15 brands × 5 models each
- Features: brand, model, year, mileage, fuel type, transmission, engine size

### Feature Engineering
- **Age** = 2024 - year
- **Mileage per year** = mileage / age (depreciation proxy)
- Categorical encoding via OrdinalEncoder (handles unseen values)
- Numerical scaling via StandardScaler

### Model: Random Forest Regressor
- 300 trees, max_features='sqrt', min_samples_leaf=2
- Pipeline includes preprocessing → scaling → regression
- Saved with `joblib.dump()` for fast loading

### Evaluation Metrics
Printed after training:
- **MAE** — Mean Absolute Error (average dollar error)
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of determination (closer to 1.0 = better)

---

## API Endpoints

| Method | Route              | Description                        |
|--------|--------------------|------------------------------------|
| GET    | `/`                | Loads prediction form              |
| POST   | `/predict`         | Accepts form, returns price        |
| GET    | `/api/models/<brand>` | Returns models for a brand (JSON) |

---

## Example Input / Output

**Input:**
- Brand: Toyota
- Model: Camry
- Year: 2019
- Mileage: 45,000 km
- Fuel: Petrol
- Transmission: Automatic
- Engine: 2,500 cc

**Output:**
```
Estimated Market Price: $18,240
Typical range: $16,781 – $19,699
```

---

## Tech Stack

| Layer       | Technology                        |
|-------------|-----------------------------------|
| Language    | Python 3.10+                      |
| ML Library  | scikit-learn (Random Forest)      |
| Data        | pandas, numpy                     |
| Model I/O   | joblib                            |
| Web Server  | Flask 3.x                         |
| Frontend    | HTML5, Bootstrap 5, JavaScript    |

---

## Future Improvements

- Integrate real car dataset (e.g. Kaggle "Used Car Price Prediction")
- Add XGBoost or LightGBM for improved accuracy
- Add SHAP explainability charts
- User authentication + prediction history
- REST API with JSON response
- Deploy to Render or Railway
