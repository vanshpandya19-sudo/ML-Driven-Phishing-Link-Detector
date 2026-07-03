# 🎣 Phishing Link Detector — ML + Flask API

> **B.Tech AI/ML Internship Project** | End-to-end Machine Learning pipeline with REST API

A complete Machine Learning project that detects phishing URLs using Python, Scikit-learn, and Flask. Extracts 12 URL-based features, trains 3 ML models, picks the best one, and serves predictions via a REST API with SQLite history logging.

---

## 📁 Project Structure

```
phishing-link-detector/
│
├── dataset/
│   ├── generate_dataset.py     # Generates synthetic URL dataset
│   └── urls_dataset.csv        # 2000 URLs (1000 legit + 1000 phishing)
│
├── notebooks/
│   ├── phishing_detector.ipynb # Jupyter notebook walkthrough
│   └── *.png                   # 10 EDA & model comparison charts
│
├── models/
│   ├── best_model.pkl          # Best trained ML model (Logistic Regression)
│   ├── scaler.pkl              # StandardScaler for feature scaling
│   ├── all_models.pkl          # All 3 trained models
│   └── model_meta.pkl          # Model metadata (name, features)
│
├── api/
│   ├── __init__.py
│   └── routes.py               # Flask API endpoints
│
├── src/
│   ├── __init__.py
│   ├── feature_extractor.py    # URL feature extraction (12 features)
│   ├── eda.py                  # Exploratory Data Analysis + plots
│   ├── train_model.py          # Model training & evaluation
│   ├── predictor.py            # Load model & predict URLs
│   └── database.py             # SQLite prediction history
│
├── app.py                      # Flask app entry point ← RUN THIS
├── requirements.txt            # Python dependencies
└── README.md                   # You are here
```

---

## 🧠 Features Extracted from URLs

| # | Feature | Description |
|---|---------|-------------|
| 1 | `url_length` | Total character length |
| 2 | `num_dots` | Number of `.` (subdomain abuse) |
| 3 | `num_hyphens` | Number of `-` (spoofed domains) |
| 4 | `has_https` | 1 if HTTPS, 0 if HTTP |
| 5 | `num_digits` | Count of numeric digits |
| 6 | `num_special_chars` | Count of `@`, `?`, `=`, `&`, `!`, `%` |
| 7 | `has_suspicious_keywords` | login, verify, secure, update, bank, account |
| 8 | `domain_length` | Length of domain/netloc only |
| 9 | `path_length` | Length of URL path |
| 10 | `num_subdomains` | Subdomain count |
| 11 | `has_ip_address` | 1 if IP address used instead of domain |
| 12 | `num_at_symbols` | Count of `@` (browser confusion trick) |

---

## 🤖 Models Trained

| Model | Accuracy | AUC |
|-------|----------|-----|
| Logistic Regression | 100% | 1.000 |
| Random Forest | 100% | 1.000 |
| Decision Tree | 100% | 0.996 |

> ✅ Best model selected automatically and saved to `models/best_model.pkl`

---

## 🚀 How to Run in VS Code (Step-by-Step)

### Step 1 — Open the Project

1. Open **VS Code**
2. Click `File` → `Open Folder`
3. Select the `phishing-link-detector` folder
4. You'll see all files in the Explorer panel on the left

---

### Step 2 — Open the Terminal

- Press `` Ctrl + ` `` (backtick) to open the integrated terminal
- OR go to `Terminal` → `New Terminal` from the top menu

---

### Step 3 — Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

> You'll see `(venv)` appear at the start of your terminal prompt — that means it worked ✅

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `flask`

---

### Step 5 — Generate the Dataset

```bash
python dataset/generate_dataset.py
```

Expected output:
```
✅  Dataset saved → dataset/urls_dataset.csv
    Total rows  : 2000
    Phishing    : 1000
    Legitimate  : 1000
```

---

### Step 6 — Run EDA (Optional — generates charts)

```bash
python src/eda.py
```

This saves 6 visualisation charts to `notebooks/` folder.

---

### Step 7 — Train the Models

```bash
python src/train_model.py
```

Expected output:
```
📂  Loaded dataset: 2000 samples
    Train : 1600 | Test : 400

📊  Training models …

  Logistic Regression     Acc=1.0000  AUC=1.0000
  Random Forest           Acc=1.0000  AUC=1.0000
  Decision Tree           Acc=1.0000  AUC=0.9963

🏆  Best model : Logistic Regression  (accuracy = 1.0000)
💾  Saved  → models/best_model.pkl
✅  Training complete!
```

---

### Step 8 — Start the Flask API

```bash
python app.py
```

Expected output:
```
✅  Database ready at phishing_history.db
🚀  Phishing Detector API running → http://127.0.0.1:5000
```

> Leave this terminal running. Open a **new terminal** for testing.

---

### Step 9 — Test the API

#### Option A — Using curl (in a new terminal)

```bash
# Single URL prediction
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d "{\"url\": \"http://secure-login.paypal.tk/verify/account\"}"

# Legitimate URL
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d "{\"url\": \"https://google.com\"}"

# Batch prediction
curl -X POST http://127.0.0.1:5000/predict/batch \
     -H "Content-Type: application/json" \
     -d "{\"urls\": [\"https://google.com\", \"http://login.verify.paypal.tk\"]}"

# View prediction history
curl http://127.0.0.1:5000/history

# View stats
curl http://127.0.0.1:5000/stats
```

#### Option B — Using a Python script

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"url": "http://secure-login.paypal.tk/verify/account"}
)
print(response.json())
```

#### Option C — Using Postman (Recommended for beginners)

1. Download **Postman** from https://www.postman.com
2. Create a new `POST` request
3. URL: `http://127.0.0.1:5000/predict`
4. Body → `raw` → `JSON`:
   ```json
   {
     "url": "http://secure-login.paypal.tk/verify/account"
   }
   ```
5. Click **Send**

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API info & endpoint list |
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Predict a single URL |
| `POST` | `/predict/batch` | Predict multiple URLs |
| `GET` | `/history?limit=20` | Recent predictions from DB |
| `GET` | `/stats` | Aggregate stats |

### Example Response — `/predict`

```json
{
  "url": "http://secure-login.paypal.tk/verify/account",
  "prediction": "Phishing",
  "confidence": 0.9998,
  "model_used": "Logistic Regression",
  "is_phishing": true
}
```

### Example Response — `/stats`

```json
{
  "total": 42,
  "phishing": 27,
  "legitimate": 15
}
```

---

## 🗂️ Quick Run Order (Summary)

```bash
# 1. Activate virtual environment
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install packages
pip install -r requirements.txt

# 3. Generate dataset
python dataset/generate_dataset.py

# 4. Train models
python src/train_model.py

# 5. Start API
python app.py

# 6. Test (new terminal)
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d "{\"url\": \"https://google.com\"}"
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| ML | Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| API | Flask |
| Database | SQLite (built-in) |
| Model Storage | Pickle |

---

## 💡 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `Model not found` error | Run `python src/train_model.py` first |
| Port 5000 already in use | Change port: `set PORT=5001 && python app.py` |
| `venv` not recognised | Use `python -m venv venv` and try again |
| Flask not starting | Make sure you're in the project root folder |

---

## 👨‍💻 Author

Built as a **B.Tech AI/ML Internship Portfolio Project**

**Skills demonstrated:** Feature Engineering · EDA · Multi-model Training · REST API · SQLite · ML Deployment

---

*Happy coding! 🚀*
