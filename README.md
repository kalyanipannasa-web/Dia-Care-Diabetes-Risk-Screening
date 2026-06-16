# Dia Care — Diabetes Risk Screening

An end-to-end diabetes-risk project: **train on Colab → serve with FastAPI → use through a Streamlit UI.**
Built on the CDC **BRFSS2015** dataset (253,680 records).

What makes it more than a basic "predict diabetes" project:
- A large, real dataset (not the 768-row Pima toy set)
- Honest handling of severe class imbalance (no-diabetes ≈ 84%)
- The *right* metrics — per-class recall, ROC-AUC, PR-AUC — not misleading accuracy
- SHAP explainability ("why is this person at risk?")
- **Calibrated** probabilities, served as a real API + UI
- **Personalized health coaching** — counterfactual "what-if" advice + targeted diet + age-appropriate exercise

## The standout feature: personalized recommendations

Instead of just returning a risk number, Dia Care tells the person *what to do about it*:

- **Counterfactuals** — "if you lose ~7% body weight, your risk drops from 62% → 56%." It re-runs the model with one modifiable factor changed at a time and reports the effect. It only ever suggests things you *can* change (never age or sex).
- **Diet guidance** — targeted to the person's own flagged factors (e.g. extra advice on salt if they have high BP, on saturated fat if high cholesterol).
- **Exercise plan** — matched to **age band** (vigorous for young adults → gentle, balance-focused for 75+) and to **mobility** (seated/low-impact options if they report difficulty walking; a "check with your doctor first" note for older or heart-history users).

> This is general, evidence-based lifestyle guidance for a screening tool — not a medical prescription. Every response carries a "consult a doctor" disclaimer.

```
diacare/
├── train_diacare_colab.ipynb   # train + evaluate + SHAP + export model  (run on Colab)
├── api/
│   ├── main.py                 # FastAPI service (/predict and /recommend)
│   ├── recommendations.py      # counterfactual + diet + exercise engine
│   ├── diabetes_model.joblib   # trained calibrated model (already included)
│   └── model_meta.json         # feature list + metrics
├── ui/
│   └── app.py                  # Streamlit front-end
├── requirements.txt
└── README.md
```

> A trained model is **already included** in `api/`, so you can run the API + UI right away without training. Re-run the notebook whenever you want to retrain or change the approach.

---

## Step 0 — Install dependencies

**What it does:** installs everything for the API and UI into your environment.
```bash
pip install -r requirements.txt
```
**Expected output:** pip downloads the packages and ends with `Successfully installed fastapi … streamlit … scikit-learn …`. No red `ERROR` lines.

---

## Step 1 — Start the FastAPI service

**What it does:** loads the trained model and exposes a `/predict` endpoint on port 8000.
```bash
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
**Expected output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```
**Check it:** open `http://localhost:8000/docs` — you should see the interactive Swagger UI with a `POST /predict`. Try it with the sample body; you should get back `risk_percent`, `risk_band`, and `contributing_factors`.

Quick test from another terminal:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"HighBP":1,"HighChol":1,"BMI":34,"GenHlth":4,"Age":10,"HeartDiseaseorAttack":1,"DiffWalk":1,"PhysActivity":0}'
```
**Expected output:** a JSON object such as `{"risk_probability":0.56,"risk_percent":56.5,"risk_band":"High", ...}`.

---

## Step 2 — Start the Streamlit UI

**What it does:** launches the web form that talks to the API. Keep the API from Step 1 running.
```bash
cd ui
streamlit run app.py
```
**Expected output:**
```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```
A browser tab opens with the **Dia Care** form. Fill it in, click **Estimate risk**, and you'll see a risk %, a Low/Moderate/High band, and the flagged risk factors.

> If the UI shows "Could not reach the API", the FastAPI service from Step 1 isn't running, or it's on a different host. Point the UI at it with:
> `DIACARE_API=http://YOUR_HOST:8000 streamlit run app.py`

---

## Step 3 — (Optional) Retrain on Colab

1. Open `train_diacare_colab.ipynb` in Google Colab.
2. **Runtime → Run all.** CPU is fine (it's tabular; you don't need a GPU here).
3. At the end it writes `diabetes_model.joblib` and `model_meta.json`. Download them and drop them into `api/` to deploy your retrained model.

**Expected output in the notebook:** the data audit prints the class balance and duplicate count; Part A prints a per-class report (note how hard *prediabetes* is); Part B prints **ROC-AUC ≈ 0.81** and draws the ROC curve; SHAP draws the feature-importance summary.

---

## Deploying on your own server (e.g. EC2)

Colab is for *training only* — it can't host a live API. Train on Colab, copy `diabetes_model.joblib` + `model_meta.json` into `api/` on your server, then run the same `uvicorn` command (consider `--port 8083` if 8081/8082 are already in use). Run Streamlit behind it, or point a separate Streamlit host at the API URL.

---

## Honest notes for your report
- **Accuracy is the wrong headline metric here.** Lead with recall on the at-risk class and PR-AUC. Explain that a false negative (missed at-risk person) is costlier than a false alarm.
- **State the duplicate decision** (we drop exact duplicates before splitting to avoid leakage).
- **Don't over-claim an ANN.** On this tabular data, gradient boosting wins; the legitimate deep-learning direction is glucose **time-series forecasting** (see the notebook's final section).
- This is a **screening** estimate, not a diagnosis — keep that disclaimer in the product.
