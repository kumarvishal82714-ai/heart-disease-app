---
title: Heart Disease Risk Predictor
emoji: ❤️
colorFrom: red
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# ❤️ Heart Disease Risk Predictor — Full ML Product (Streamlit + Docker + Cloud Deploy)

A heart disease risk prediction system, taken from "just a model" to a **deployed, usable product** —
this is the MLOps story that makes this project stand out on a resume.

🔗 **Live Demo:** https://huggingface.co/spaces/vishal2319/heart-disease-app

---

## 📦 Project Structure
```
heart-disease-app/
├── train_model.py     # Trains RandomForest model, saves model.pkl + scaler.pkl + metrics.json
├── app.py              # Streamlit dashboard (the actual product UI)
├── requirements.txt    # Python dependencies
├── Dockerfile           # Containerizes the whole app
├── model.pkl             # Trained model (generated)
├── scaler.pkl             # Feature scaler (generated)
└── metrics.json           # Model performance metrics (generated)
```

---

## STEP 1 — Train the model
```bash
pip install -r requirements.txt
python train_model.py
```
This script:
- Loads the dataset (13 standard UCI Heart Disease features: age, sex, cp, trestbps, chol, etc.)
- Scales features using `StandardScaler`
- Trains a `RandomForestClassifier`
- Saves `model.pkl`, `scaler.pkl`, and `metrics.json`

> 💡 If you have a real UCI dataset (e.g. from your internship/project), replace `generate_synthetic_data()` in `train_model.py` with `pd.read_csv("your_dataset.csv")` — keep the column names the same.

---

## STEP 2 — Run locally with Streamlit
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser, where you can enter patient data via sliders/dropdowns and get a live prediction. **This is the actual product** — not just a Jupyter notebook.

---

## STEP 3 — Containerize with Docker
Docker matters here because it shows you can run your app **identically on any machine or cloud** — exactly the skill companies look for in "production-ready" candidates.

```bash
# Build the image
docker build -t heart-disease-app .

# Run the container
docker run -p 8501:8501 heart-disease-app
```
Visit `http://localhost:8501` again — this time the app is running inside Docker.

**What the Dockerfile does:**
1. Uses the lightweight Python 3.11 slim base image
2. Copies `requirements.txt` first and installs dependencies (for better Docker layer caching)
3. Trains the model at build time, baking it into the image
4. Exposes port 8501 (Streamlit's default port)
5. Automatically launches the Streamlit server when the container starts

---

## STEP 4 — Push to GitHub
```bash
git init
git add .
git commit -m "Heart disease risk predictor - full ML product"
git branch -M main
git remote add origin https://github.com/<your-username>/heart-disease-app.git
git push -u origin main
```

---

## STEP 5 — Deploy on Hugging Face Spaces
1. Create an account at [huggingface.co](https://huggingface.co)
2. **New Space** → give it a name → select **Docker** as the SDK
3. Upload the project files (`app.py`, `train_model.py`, `requirements.txt`, `Dockerfile`, `README.md`)
4. The Space automatically builds and deploys
5. You get a public URL like: `https://huggingface.co/spaces/<username>/heart-disease-app`

---

## 🎤 Talking Points for Interviews
- **"Why Docker?"** → Reproducibility. The model that runs locally will run identically in the cloud — solving the classic "works on my machine" problem.
- **"Why Streamlit and not just a notebook?"** → Non-technical stakeholders can use the UI without touching code.
- **"What would you improve for production?"** → Real dataset (UCI/Kaggle), model monitoring/logging, CI/CD pipeline (GitHub Actions), authentication, input validation, and a proper backend (FastAPI) separating inference from the UI.

---

## 🛠️ Tech Stack
`Python` · `scikit-learn` · `Streamlit` · `Docker` · `Pandas` · `NumPy` · `Hugging Face Spaces`

---

## 📄 Disclaimer
This tool is built for educational/demonstration purposes only and is **not intended for real medical diagnosis**. The model is trained on synthetic data designed to mimic realistic clinical patterns.
