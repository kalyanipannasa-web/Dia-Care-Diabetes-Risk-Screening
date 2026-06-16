"""
Dia Care - personalized recommendation engine.

Three parts:
  1. Counterfactuals  -> "if you change X, your risk drops from A% to B%"
  2. Diet guidance    -> targeted to the person's flagged risk factors
  3. Exercise plan    -> matched to age band and mobility

IMPORTANT: This is general, evidence-based lifestyle guidance for a *screening*
tool, not a medical prescription. All advice ends with a "see a clinician" note.
Recommendations only ever touch MODIFIABLE factors (never age or sex).
"""
import pandas as pd

AGE_BANDS = {1:"18-24",2:"25-29",3:"30-34",4:"35-39",5:"40-44",6:"45-49",
             7:"50-54",8:"55-59",9:"60-64",10:"65-69",11:"70-74",12:"75-79",13:"80+"}


def _risk(model, features, row_dict):
    """Predict risk probability for a single patient dict."""
    row = pd.DataFrame([[row_dict[f] for f in features]], columns=features)
    return float(model.predict_proba(row)[0, 1])


def counterfactuals(model, features, patient: dict):
    """
    Re-run the model with one modifiable factor changed at a time,
    and report how much each change lowers the risk.
    """
    base = _risk(model, features, patient)
    results = []

    def test(label, changes):
        p = dict(patient)
        p.update(changes)
        new = _risk(model, features, p)
        if new < base - 0.005:   # only show if it actually helps
            results.append({
                "action": label,
                "new_risk_percent": round(new * 100, 1),
                "drop_percent_points": round((base - new) * 100, 1),
            })

    # Weight: clinically, ~7% body-weight loss is the proven diabetes-prevention target
    if patient["BMI"] >= 25:
        target = round(patient["BMI"] * 0.93, 1)
        test(f"Lose ~7% body weight (BMI {patient['BMI']} → {target})", {"BMI": target})
    if patient.get("PhysActivity", 1) == 0:
        test("Start regular physical activity (≥150 min/week)", {"PhysActivity": 1})
    if patient.get("Smoker", 0) == 1:
        test("Quit smoking", {"Smoker": 0})
    if patient.get("HvyAlcoholConsump", 0) == 1:
        test("Cut heavy alcohol use", {"HvyAlcoholConsump": 0})
    if patient.get("Fruits", 1) == 0:
        test("Eat fruit daily", {"Fruits": 1})
    if patient.get("Veggies", 1) == 0:
        test("Eat vegetables daily", {"Veggies": 1})

    # Combined "do all the lifestyle changes" scenario
    combo = dict(patient)
    if patient["BMI"] >= 25:
        combo["BMI"] = round(patient["BMI"] * 0.93, 1)
    combo.update({"PhysActivity": 1, "Smoker": 0, "HvyAlcoholConsump": 0,
                  "Fruits": 1, "Veggies": 1})
    combo_risk = _risk(model, features, combo)

    results.sort(key=lambda x: -x["drop_percent_points"])
    return {
        "current_risk_percent": round(base * 100, 1),
        "single_changes": results,
        "all_changes_combined_percent": round(combo_risk * 100, 1),
        "combined_drop_percent_points": round((base - combo_risk) * 100, 1),
    }


def diet_recommendations(patient: dict):
    """Evidence-based, qualitative diet guidance targeted to flagged factors."""
    tips = [
        "Build meals around whole grains, beans/lentils, and non-starchy vegetables.",
        "Swap sugary drinks (soda, sweetened tea/juice) for water or unsweetened drinks — this is one of the biggest wins.",
        "Choose whole fruit over fruit juice; pair carbs with protein or fibre to blunt sugar spikes.",
    ]
    if patient["BMI"] >= 25:
        tips.append("For weight: keep portion sizes moderate and limit calorie-dense fried/processed foods. Aim for gradual, steady loss — not crash dieting.")
    if patient.get("Fruits", 1) == 0:
        tips.append("You reported no daily fruit — add 1–2 servings a day (berries, apple, guava, etc.).")
    if patient.get("Veggies", 1) == 0:
        tips.append("You reported no daily vegetables — aim to fill half your plate with vegetables.")
    if patient.get("HighChol", 0) == 1:
        tips.append("For cholesterol: reduce saturated fat (fatty red meat, butter, fried food) and favour nuts, fish, and olive oil.")
    if patient.get("HighBP", 0) == 1:
        tips.append("For blood pressure: cut back on salt and very salty packaged snacks; more potassium-rich foods (vegetables, fruit, dal).")
    return tips


def exercise_recommendations(patient: dict):
    """Exercise plan tailored to age band and mobility."""
    age = patient.get("Age", 7)
    band = AGE_BANDS.get(age, "adult")
    diff_walk = patient.get("DiffWalk", 0) == 1
    heart = patient.get("HeartDiseaseorAttack", 0) == 1

    if diff_walk:
        plan = {
            "focus": "Low-impact and seated options (you reported difficulty walking)",
            "activities": ["Chair-based exercises and seated marching",
                           "Water exercise / swimming (easy on joints)",
                           "Gentle resistance bands while seated",
                           "Upper-body stretches and balance work with support"],
            "weekly_goal": "Start with 10-minute sessions, build toward ~150 min/week as comfortable.",
        }
    elif age <= 5:        # 18-44
        plan = {
            "focus": "You can handle moderate-to-vigorous activity",
            "activities": ["Brisk walking, jogging, or cycling",
                           "Sports you enjoy (badminton, football, swimming)",
                           "Strength training 2–3×/week"],
            "weekly_goal": "150–300 min moderate, or 75–150 min vigorous, per week.",
        }
    elif age <= 8:        # 45-59
        plan = {
            "focus": "Moderate activity with strength work",
            "activities": ["Brisk walking or cycling 30 min most days",
                           "Swimming or low-impact aerobics",
                           "Light strength training 2×/week"],
            "weekly_goal": "~150 min moderate activity per week.",
        }
    elif age <= 11:       # 60-74
        plan = {
            "focus": "Lower-impact activity plus balance",
            "activities": ["Daily walking at a comfortable pace",
                           "Swimming or water aerobics",
                           "Light strength bands and balance exercises (e.g., tai chi)"],
            "weekly_goal": "Aim for ~150 min/week, split into short sessions.",
        }
    else:                 # 75+
        plan = {
            "focus": "Gentle, safety-first movement",
            "activities": ["Short, frequent walks",
                           "Chair exercises and gentle stretching",
                           "Balance and flexibility work (tai chi, gentle yoga)"],
            "weekly_goal": "Move a little every day; even 10 min helps. Prioritise not falling.",
        }

    notes = ["Start gradually and increase slowly."]
    if heart or age >= 9:
        notes.append("Because of your age/heart-history, check with a doctor before starting a new exercise routine.")
    plan["notes"] = notes
    plan["age_band"] = band
    return plan


def build(model, features, patient: dict):
    return {
        "counterfactuals": counterfactuals(model, features, patient),
        "diet": diet_recommendations(patient),
        "exercise": exercise_recommendations(patient),
        "disclaimer": "General lifestyle guidance from a screening tool — not a diagnosis or treatment plan. Consult a doctor for personal medical advice.",
    }
