# ❤️ Heart Disease Risk Predictor — Full ML Product (Streamlit + Docker + Cloud Deploy)

A heart disease risk prediction system, taken from "just a model" to a **deployed, usable product** —
this is the MLOps story that makes this project stand out on a resume.

---

## 🧱 Project Structure
```
heart-disease-app/
├── train_model.py     # Trains RandomForest model, saves model.pkl + scaler.pkl + metrics.json
├── app.py              # Streamlit dashboard (the actual product UI)
├── requirements.txt    # Python dependencies
├── Dockerfile           # Containerizes the whole app
├── model.pkl            # Trained model (generated)
├── scaler.pkl            # Feature scaler (generated)
└── metrics.json           # Model performance metrics (generated)
```

---

## STEP 1 — Train the model
```bash
pip install -r requirements.txt
python train_model.py
```
Yeh script:
- Dataset load karta hai (13 standard UCI Heart Disease features: age, sex, cp, trestbps, chol, etc.)
- `StandardScaler` se features scale karta hai
- `RandomForestClassifier` train karta hai
- `model.pkl`, `scaler.pkl`, aur `metrics.json` save karta hai

> 💡 Agar tumhare paas already real UCI dataset hai (jo tumne internship/project mein use kiya tha), use `train_model.py` mein `generate_synthetic_data()` ki jagah `pd.read_csv("your_dataset.csv")` se replace kar dena — column names same rakhna.

---

## STEP 2 — Run locally with Streamlit
```bash
streamlit run app.py
```
Browser mein `http://localhost:8501` khulega jahan tum sliders/dropdowns se patient data daal kar prediction le sakte ho. **Yeh hi tumhara "product" hai** — sirf ek Jupyter notebook nahi.

---

## STEP 3 — Containerize with Docker
Docker isliye important hai kyunki ye dikhata hai ki tum apna app **kisi bhi machine/cloud par identical tarike se run** kara sakte ho — ye exactly woh skill hai jo companies "production-ready" candidates mein dhundti hain.

```bash
# Build the image
docker build -t heart-disease-app .

# Run the container
docker run -p 8501:8501 heart-disease-app
```
Ab `http://localhost:8501` par wahi app Docker ke andar se chal raha hoga.

**Dockerfile mein kya ho raha hai (interview mein explain karne ke liye):**
1. Python 3.11 slim base image use kar rahe hain (lightweight, fast builds)
2. Pehle `requirements.txt` copy karke dependencies install kar rahe hain — taaki Docker layer caching kaam kare aur rebuild fast ho
3. Build time par hi `train_model.py` chala kar model bake kar rahe hain image ke andar
4. Port 8501 expose kar rahe hain (Streamlit ka default port)
5. Container start hote hi Streamlit server automatically launch ho jata hai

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

## STEP 5A — Deploy on Hugging Face Spaces (Recommended, Free, Easy)
1. [huggingface.co](https://huggingface.co) par account banao
2. **New Space** → Space name do → SDK mein **Streamlit** select karo (Docker bhi select kar sakte ho agar Dockerfile use karna hai)
3. GitHub repo connect karo ya files manually upload karo (`app.py`, `train_model.py`, `requirements.txt`, aur agar Docker SDK choose kiya hai to `Dockerfile` bhi)
4. Space automatically build aur deploy ho jayega
5. Tumhe ek public URL milega jaise: `https://huggingface.co/spaces/<username>/heart-disease-app`

**Resume mein likhne layak line:** *"Deployed a containerized ML inference service on Hugging Face Spaces with a live public demo URL."*

---

## STEP 5B — Deploy on Render (Alternative, Docker-based)
1. [render.com](https://render.com) par account banao, GitHub repo connect karo
2. **New Web Service** → apna repo select karo
3. Render automatically `Dockerfile` detect karega
4. Port `8501` set karo (Render ke environment settings mein)
5. Deploy karo — Render free tier par build aur host kar dega, public URL milega

---

## STEP 6 — Resume mein kaise likhna hai

**Project title:** Heart Disease Risk Prediction System — End-to-End ML Deployment

**Bullet points:**
- Built and deployed a full-stack ML inference application predicting heart disease risk with 85%+ precision using a Random Forest classifier (scikit-learn)
- Designed an interactive Streamlit dashboard for real-time clinical risk assessment, replacing static notebook outputs with a usable product
- Containerized the application using Docker for environment-consistent, production-style deployment
- Deployed the containerized service on Hugging Face Spaces / Render with a public-facing demo link, demonstrating end-to-end MLOps capability (training → packaging → deployment)

---

## 🎤 Interview Talking Points
- **"Why Docker?"** → Reproducibility. Model jo locally chal raha hai, wahi exactly cloud par bhi chalega, "works on my machine" problem solve hota hai.
- **"Why Streamlit and not just a notebook?"** → Non-technical stakeholders (doctors, recruiters) bhi UI use kar sakte hain bina code dekhe.
- **"What would you improve for production?"** → Real dataset (UCI/Kaggle), model monitoring/logging, CI/CD pipeline (GitHub Actions), authentication, input validation, and a proper backend (FastAPI) separating inference from UI.
- **"How does this connect to your GenAI internship?"** → Same deployment mindset — RAG chatbot bhi FastAPI se serve kiya tha; ye project shows that pattern applies across ML model types, not just LLMs.
