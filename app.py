from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

app = Flask(__name__)

# ------------------ your existing model & data loading ------------------
# (unchanged)
model = tf.keras.models.load_model("addiction_model.keras")
scaler_X = joblib.load("scaler_X.pkl")
scaler_y = joblib.load("scaler_y.pkl")

features = [
    'Age', 'Daily_Usage_Hours', 'Sleep_Hours', 'Academic_Performance',
    'Social_Interactions', 'Exercise_Hours', 'Anxiety_Level', 'Depression_Level',
    'Self_Esteem', 'Parental_Control', 'Screen_Time_Before_Bed',
    'Phone_Checks_Per_Day', 'Apps_Used_Daily', 'Time_on_Social_Media',
    'Time_on_Gaming', 'Time_on_Education', 'Family_Communication',
    'Weekend_Usage_Hours',
    'Gender_Male', 'Gender_Other',
    'School_Grade_11th', 'School_Grade_12th', 'School_Grade_7th',
    'School_Grade_8th', 'School_Grade_9th',
    'Phone_Usage_Purpose_Education', 'Phone_Usage_Purpose_Gaming',
    'Phone_Usage_Purpose_Other', 'Phone_Usage_Purpose_Social Media'
]

# ------------------ keep your original tips and risks EXACTLY ------------------
motivation_tips = {
    "Low": [
        "Keep a balanced daily routine with gadgets.",
        "Maintain healthy sleep schedule.",
        "Take regular breaks from screen.",
        "Stay physically active.",
        "Spend time with family and friends offline.",
        "Engage in hobbies.",
        "Track your screen usage occasionally.",
        "Reward yourself for staying on track."
    ],
    "Moderate": [
        "Schedule phone-free periods each day.",
        "Use apps that limit screen time.",
        "Take breaks from social media every hour.",
        "Keep phone away from bed at night.",
        "Replace some screen time with physical activity.",
        "Set small daily goals to reduce gadget usage.",
        "Talk to family/friends about your usage.",
        "Reflect on why you use gadgets and try alternatives."
    ],
    "High": [
        "Set strict daily limits for screen time.",
        "Replace phone time with hobbies or outdoor activities.",
        "Avoid using phone at least 1 hour before bed.",
        "Seek support from family or friends.",
        "Use focus apps to block distracting apps.",
        "Plan your day offline first before using gadgets.",
        "Monitor your usage daily and log it.",
        "Consider professional counseling if needed."
    ]
}

health_risks = {
    "Low": [
        "Minor eye strain may occur.",
        "Occasional headaches possible.",
        "Minimal sleep disruption.",
        "Mood generally stable.",
        "Social life is normal."
    ],
    "Moderate": [
        "Frequent eye strain and headaches.",
        "Sleep disturbances are common.",
        "Anxiety and irritability may appear.",
        "Short attention span can affect studies.",
        "Less engagement in offline activities."
    ],
    "High": [
        "Severe eye strain and chronic headaches.",
        "Chronic sleep deprivation.",
        "High anxiety and depressive symptoms.",
        "Social isolation, conflicts with family and friends.",
        "Low self-esteem and difficulty concentrating.",
        "Neglect of hobbies and responsibilities."
    ]
}

academic_risk = {
    "Low": ["Minimal impact on academics."],
    "Moderate": ["Slight drop in academic performance due to distractions."],
    "High": ["Significant reduction in academic performance is likely if addiction continues."]
}

# ------------------ chatbot session storage ------------------
# simple in-memory sessions keyed by user_id (timestamp or random string from client)
user_sessions = {}

# ------------------ helper: classification from percentage (your requested rule) ------------------
def classify_stage_from_percentage(p):
    """User-specified mapping:
       <30 => Low, 30-69 => Moderate, >=70 => High
    """
    try:
        p = float(p)
    except Exception:
        return "Low"
    if p < 30:
        return "Low"
    elif p < 70:
        return "Moderate"
    else:
        return "High"

# ------------------ Chatbot page route (renders the single-file template) ------------------
@app.route('/chatbot')
def chatbot():
    # Make sure templates/chatbot.html exists (provided below)
    return render_template('chatbot.html')

# ------------------ Chatbot API ------------------
@app.route('/chatbot_api', methods=['POST'])
def chatbot_api():
    """
    Expected JSON payload from client (chat widget)
    {
        "user_id": "<unique id>",
        "action": "submit_percentage" | "next" | "restart",
        "percentage": 45   # only for submit_percentage
    }
    """
    data = request.get_json() or {}
    user_id = str(data.get("user_id", "anon"))
    action = data.get("action", "")
    # if percentage provided (on initial submit)
    percentage = data.get("percentage", None)

    # Initialize session if missing
    if user_id not in user_sessions:
        user_sessions[user_id] = {
            "motivation_index": 0,
            "health_index": 0,
            "academic_index": 0,
            "step": "idle",   # idle until percentage provided
            "stage": None
        }
    session = user_sessions[user_id]

    # Restart (clear session)
    if action == "restart":
        user_sessions[user_id] = {
            "motivation_index": 0,
            "health_index": 0,
            "academic_index": 0,
            "step": "idle",
            "stage": None
        }
        return jsonify({"reply": "Session restarted. Please enter your percentage to begin.", "finished": False})

    # Submit percentage -> classify and start motivation
    if action == "submit_percentage":
        if percentage is None:
            return jsonify({"reply": "Please send a percentage (0-100).", "finished": False})
        stage = classify_stage_from_percentage(percentage)
        session["stage"] = stage
        session["step"] = "motivation"
        session["motivation_index"] = 0
        # send first motivation tip
        tips = motivation_tips.get(stage, ["Stay positive!"])
        reply = f"Stage: **{stage}** — Let's start with Motivation tips.\n\n• {tips[0]}"
        return jsonify({"reply": reply, "finished": False})

    # Next action -> advance through motivation -> health -> academic
    if action == "next":
        stage = session.get("stage")
        if not stage:
            return jsonify({"reply": "Please submit your percentage first.", "finished": False})

        step = session.get("step", "motivation")

        # MOTIVATION
        if step == "motivation":
            idx = session.get("motivation_index", 0)
            tips = motivation_tips[stage]
            idx += 1
            if idx < len(tips):
                session["motivation_index"] = idx
                reply = f"• {tips[idx]}"
                return jsonify({"reply": reply, "finished": False})
            else:
                # move to health
                session["step"] = "health"
                session["health_index"] = 0
                return jsonify({"reply": "Now let's talk about your health risks. Click Next to continue.", "finished": False})

        # HEALTH
        if step == "health":
            idx = session.get("health_index", 0)
            risks = health_risks[stage]
            idx += 1
            if idx < len(risks):
                session["health_index"] = idx
                reply = f"• {risks[idx]}"
                return jsonify({"reply": reply, "finished": False})
            else:
                session["step"] = "academic"
                session["academic_index"] = 0
                return jsonify({"reply": "Next, let's check how your academics might be affected. Click Next to continue.", "finished": False})

        # ACADEMIC
        if step == "academic":
            idx = session.get("academic_index", 0)
            impacts = academic_risk[stage]
            idx += 1
            if idx < len(impacts):
                session["academic_index"] = idx
                reply = f"• {impacts[idx]}"
                return jsonify({"reply": reply, "finished": False})
            else:
                session["step"] = "end"
                return jsonify({"reply": "Thank you! Stay mindful of your gadget usage. (Chat closed)", "finished": True})

        # END or unknown
        if session.get("step") == "end":
            return jsonify({"reply": "Conversation already ended. Click Restart to begin again.", "finished": True})

        return jsonify({"reply": "Something went wrong in the flow.", "finished": False})

    # Unknown action
    return jsonify({"reply": "Unknown action. Use submit_percentage, next, or restart.", "finished": False})

# ------------------ The remaining routes (survey, stages, predict, etc.) are preserved ------------------
@app.route('/')
def index():
    return render_template('survey.html')

@app.route('/stages')
def stages():
    return render_template('stages.html')

# Keep your previous placeholder route (if you want)
# Note: we already defined /chatbot route above
# @app.route('/chatbot')
# def chatbot():
#     return "<h1>Chatbot Coming Soon 🤖</h1>"

@app.route('/predict', methods=['POST'])
def predict():
    form = request.form
    data = {col: 0 for col in features}

    # Required numeric fields
    data['Age'] = int(form.get('Age', 16))
    data['Daily_Usage_Hours'] = float(form['Daily_Usage_Hours'])
    data['Weekend_Usage_Hours'] = float(form['Weekend_Usage_Hours'])
    data['Sleep_Hours'] = float(form['Sleep_Hours'])
    data['Academic_Performance'] = float(form['Academic_Performance'])
    data['Exercise_Hours'] = float(form['Exercise_Hours'])
    data['Anxiety_Level'] = float(form['Anxiety_Level'])
    data['Depression_Level'] = float(form['Depression_Level'])
    data['Self_Esteem'] = float(form['Self_Esteem'])
    data['Parental_Control'] = float(form['Parental_Control'])
    data['Screen_Time_Before_Bed'] = float(form['Screen_Time_Before_Bed'])
    data['Phone_Checks_Per_Day'] = float(form['Phone_Checks_Per_Day'])
    data['Apps_Used_Daily'] = float(form['Apps_Used_Daily'])
    data['Time_on_Social_Media'] = float(form['Time_on_Social_Media'])
    data['Time_on_Gaming'] = float(form['Time_on_Gaming'])
    data['Time_on_Education'] = float(form['Time_on_Education'])
    data['Family_Communication'] = float(form['Family_Communication'])
    
    # Gender
    gender = form.get('Gender', 'Female')
    if gender == "Male": data["Gender_Male"] = 1
    elif gender == "Other": data["Gender_Other"] = 1

    # School grade
    grade = form.get('Grade', None)
    if grade == "7th": data["School_Grade_7th"] = 1
    elif grade == "8th": data["School_Grade_8th"] = 1
    elif grade == "9th": data["School_Grade_9th"] = 1
    elif grade == "11th": data["School_Grade_11th"] = 1
    elif grade == "12th": data["School_Grade_12th"] = 1

    # Phone usage purpose
    purpose = form.get('Phone_Usage_Purpose', 'Other')
    if purpose == "Education": data["Phone_Usage_Purpose_Education"] = 1
    elif purpose == "Gaming": data["Phone_Usage_Purpose_Gaming"] = 1
    elif purpose == "Other": data["Phone_Usage_Purpose_Other"] = 1
    elif purpose == "Social Media": data["Phone_Usage_Purpose_Social Media"] = 1

    # Prepare DataFrame & predict
    user_df = pd.DataFrame([data])
    user_scaled = scaler_X.transform(user_df)
    prediction_scaled = model.predict(user_scaled)
    prediction = scaler_y.inverse_transform(prediction_scaled)[0][0]

    # Convert 0–10 to 0–100
    pred_percentage = min(max(prediction * 10, 0), 100)
    stage = addiction_stage(pred_percentage)
    forecast_score, expected_drop = academic_forecast(data['Academic_Performance'], stage)

    # Message
    message = f"If your addiction continues at this level, your academic performance may reduce by approximately {expected_drop:.2f}%."

    return render_template(
        'result.html',
        percentage=round(pred_percentage, 2),
        stage=stage,
        forecast=forecast_score,
        message=message
    )

# Keep helper functions (unchanged)
def addiction_stage(pred):
    if pred < 40:
        return "Low"
    elif pred < 70:
        return "Moderate"
    else:
        return "High"

def academic_forecast(current_score, stage):
    if stage == "Low":
        reduction = np.random.uniform(0, 2)
    elif stage == "Moderate":
        reduction = np.random.uniform(2, 7)
    else:
        reduction = np.random.uniform(7, 15)
    forecast_score = max(0, current_score - reduction)
    return round(forecast_score, 2), round(reduction, 2)

if __name__ == '__main__':
    app.run(debug=True)
