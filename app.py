"""
Dia Care - Streamlit UI
A friendly form that sends patient inputs to the FastAPI backend and shows the risk.

Run:  streamlit run app.py
(Make sure the FastAPI service is running first - see README.)
"""
import os
import requests
import streamlit as st

API_URL = os.environ.get("DIACARE_API", "http://localhost:8000")

st.set_page_config(page_title="Dia Care", page_icon="🩺", layout="centered")
st.title("🩺 Dia Care — Diabetes Risk Screening")
st.caption("Calibrated risk estimate from the CDC BRFSS2015 model. Screening only, not a diagnosis.")

AGE_BANDS = {1:"18-24",2:"25-29",3:"30-34",4:"35-39",5:"40-44",6:"45-49",
             7:"50-54",8:"55-59",9:"60-64",10:"65-69",11:"70-74",12:"75-79",13:"80+"}

def yn(label, default=0, help=None):
    return 1 if st.selectbox(label, ["No", "Yes"], index=default, help=help) == "Yes" else 0

with st.form("patient"):
    st.subheader("Health profile")
    c1, c2 = st.columns(2)
    with c1:
        HighBP = yn("High blood pressure?")
        HighChol = yn("High cholesterol?")
        HeartDiseaseorAttack = yn("Heart disease / heart attack?")
        Stroke = yn("Ever had a stroke?")
        DiffWalk = yn("Difficulty walking / climbing stairs?")
        BMI = st.number_input("BMI", 12.0, 80.0, 28.0, 0.5)
    with c2:
        GenHlth = st.slider("General health (1 excellent → 5 poor)", 1, 5, 3)
        PhysHlth = st.slider("Days physically unwell (last 30)", 0, 30, 0)
        MentHlth = st.slider("Days mentally unwell (last 30)", 0, 30, 0)
        Age = st.select_slider("Age band", options=list(AGE_BANDS),
                               value=7, format_func=lambda k: AGE_BANDS[k])
        Sex = 1 if st.radio("Sex", ["Female", "Male"], horizontal=True) == "Male" else 0

    st.subheader("Lifestyle")
    c3, c4 = st.columns(2)
    with c3:
        PhysActivity = yn("Physical activity in last 30 days?", default=1)
        Fruits = yn("Eats fruit daily?", default=1)
        Veggies = yn("Eats vegetables daily?", default=1)
    with c4:
        Smoker = yn("Smoked 100+ cigarettes in life?")
        HvyAlcoholConsump = yn("Heavy alcohol consumption?")

    with st.expander("Access to care & socioeconomic (optional)"):
        CholCheck = yn("Cholesterol checked in last 5 yrs?", default=1)
        AnyHealthcare = yn("Has any health coverage?", default=1)
        NoDocbcCost = yn("Skipped doctor due to cost?")
        Education = st.slider("Education level (1-6)", 1, 6, 4)
        Income = st.slider("Income band (1-8)", 1, 8, 5)

    submitted = st.form_submit_button("Estimate risk", use_container_width=True)

if submitted:
    payload = dict(HighBP=HighBP, HighChol=HighChol, CholCheck=CholCheck, BMI=BMI,
                   Smoker=Smoker, Stroke=Stroke, HeartDiseaseorAttack=HeartDiseaseorAttack,
                   PhysActivity=PhysActivity, Fruits=Fruits, Veggies=Veggies,
                   HvyAlcoholConsump=HvyAlcoholConsump, AnyHealthcare=AnyHealthcare,
                   NoDocbcCost=NoDocbcCost, GenHlth=GenHlth, MentHlth=MentHlth,
                   PhysHlth=PhysHlth, DiffWalk=DiffWalk, Sex=Sex, Age=Age,
                   Education=Education, Income=Income)
    try:
        r = requests.post(f"{API_URL}/recommend", json=payload, timeout=15)
        r.raise_for_status()
        out = r.json()
    except Exception as e:
        st.error(f"Could not reach the API at {API_URL}. Is it running?\n\n{e}")
        st.stop()

    pct = out["risk_percent"]
    band = out["risk_band"]
    color = {"Low": "🟢", "Moderate": "🟠", "High": "🔴"}[band]
    st.metric("Estimated diabetes risk", f"{pct}%", help="Calibrated probability")
    st.progress(min(pct / 100, 1.0))
    st.subheader(f"{color} {band} risk")

    # --- Counterfactuals: what lowers YOUR risk ---
    cf = out["counterfactuals"]
    if cf["single_changes"]:
        st.markdown("### 🔧 What would lower your risk")
        for c in cf["single_changes"]:
            st.success(f"**{c['action']}** → risk drops to **{c['new_risk_percent']}%** "
                       f"(−{c['drop_percent_points']} points)")
        if cf["combined_drop_percent_points"] > 0:
            st.info(f"**Doing all the lifestyle changes together** → "
                    f"about **{cf['all_changes_combined_percent']}%** "
                    f"(−{cf['combined_drop_percent_points']} points from where you are now).")
    else:
        st.info("No single lifestyle change moved the estimate much — keep up the healthy habits and focus on the diet/exercise tips below.")

    # --- Diet ---
    st.markdown("### 🥗 Diet suggestions")
    for tip in out["diet"]:
        st.write(f"- {tip}")

    # --- Exercise ---
    ex = out["exercise"]
    st.markdown(f"### 🏃 Exercise plan (age band {ex['age_band']})")
    st.write(f"*{ex['focus']}*")
    for a in ex["activities"]:
        st.write(f"- {a}")
    st.write(f"**Weekly goal:** {ex['weekly_goal']}")
    for n in ex["notes"]:
        st.caption("⚠️ " + n)

    st.divider()
    st.info(out["disclaimer"])
