import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Obesity / Health Risk Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR STYLING ---
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.result-box { padding: 25px; border-radius: 12px; margin-top: 20px; text-align: center; box-shadow: 0 8px 16px rgba(0, 0, 0, 0.08); transition: transform 0.2s ease-in-out; }
.result-box:hover { transform: translateY(-5px); }
.low-risk { background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%); color: #155724; border: 1px solid #c3e6cb; }
.moderate-risk { background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%); color: #856404; border: 1px solid #ffeeba; }
.high-risk { background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%); color: #721c24; border: 1px solid #f5c6cb; }
.bmi-box { padding: 20px; border-radius: 12px; background: linear-gradient(135deg, #f8f9fa 0%, #e2e3e5 100%); color: #383d41; margin-top: 15px; text-align: center; border: 1px solid #d6d8db; box-shadow: 0 4px 8px rgba(0, 0, 0, 0.04); }
.styled-heading { font-weight: 700; color: #1f2937; margin-bottom: 0.5rem; }
.styled-subheading { font-weight: 600; color: #4b5563; margin-bottom: 0.5rem; }
i.icon-spacing { margin-right: 10px; }

/* Mobile Responsiveness */
@media (max-width: 768px) {
    .result-box { padding: 15px; margin-top: 15px; }
    .result-box h2 { font-size: 1.5rem !important; }
    .result-box h4 { font-size: 1.1rem !important; }
    .result-box p { font-size: 1rem !important; }
    .bmi-box { padding: 15px; }
    .bmi-box h3 { font-size: 1.2rem !important; }
    .styled-heading { font-size: 1.6rem !important; }
    .styled-subheading { font-size: 1.3rem !important; }
    .stNumberInput, .stSelectbox, .stSlider { margin-bottom: 0.8rem; }
}
</style>
""", unsafe_allow_html=True)


# --- HELPERS AND MAPPINGS ---
def load_model():
    model_path = "obesity_pipeline.pkl"
    if os.path.exists(model_path):
        try:
            # Monkeypatch missing class from older scikit-learn versions
            import sklearn.compose._column_transformer as ct
            if not hasattr(ct, '_RemainderColsList'):
                class _RemainderColsList(list):
                    pass
                ct._RemainderColsList = _RemainderColsList
                
            model = joblib.load(model_path)
            
            # Monkeypatch instantiated ColumnTransformers that are missing the new attribute
            if hasattr(model, 'steps'):
                for name, step in model.steps:
                    if type(step).__name__ == 'ColumnTransformer':
                        if not hasattr(step, '_name_to_fitted_passthrough'):
                            step._name_to_fitted_passthrough = {}
            return model, None
        except Exception as e:
            return None, f"Error loading model: {str(e)}"
    else:
        return None, "Model file 'obesity_pipeline.pkl' not found. Please ensure it is in the same directory as this app."

def get_risk_mapping(prediction):
    # Map model integer outputs back to original target strings
    class_mapping = {
        0: "Insufficient_Weight",
        1: "Normal_Weight",
        2: "Obesity_Type_I",
        3: "Obesity_Type_II",
        4: "Obesity_Type_III",
        5: "Overweight_Level_I",
        6: "Overweight_Level_II"
    }
    
    # If the prediction is an integer, get its string representation
    if isinstance(prediction, (int, np.integer)):
        prediction = class_mapping.get(prediction, "Unknown_Risk")
    elif isinstance(prediction, np.ndarray) and len(prediction) > 0:
        val = prediction[0]
        prediction = class_mapping.get(val, "Unknown_Risk") if isinstance(val, (int, np.integer)) else val
    
    # Map string predictions to Risk Levels and recommendations
    mapping = {
        "Insufficient_Weight": {
            "risk_level": "Low Risk",
            "class_css": "low-risk",
            "recommendation": "Maintain balanced nutrition and monitor your health closely."
        },
        "Normal_Weight": {
            "risk_level": "Low Risk",
            "class_css": "low-risk",
            "recommendation": "Great job! Encourage maintaining your healthy habits and lifestyle."
        },
        "Overweight_Level_I": {
            "risk_level": "Moderate Risk",
            "class_css": "moderate-risk",
            "recommendation": "Consider incorporating more physical activity and a balanced diet."
        },
        "Overweight_Level_II": {
            "risk_level": "Moderate Risk",
            "class_css": "moderate-risk",
            "recommendation": "Advised to increase exercise and monitor dietary habits. Consider consulting a nutritionist."
        },
        "Obesity_Type_I": {
            "risk_level": "High Risk",
            "class_css": "high-risk",
            "recommendation": "Recommended to seek professional health guidance to improve lifestyle habits."
        },
        "Obesity_Type_II": {
            "risk_level": "High Risk",
            "class_css": "high-risk",
            "recommendation": "High risk of health complications. Please consult a healthcare professional for a personalized plan."
        },
        "Obesity_Type_III": {
            "risk_level": "High Risk",
            "class_css": "high-risk",
            "recommendation": "Severe health risk. Seeking immediate professional medical guidance is highly advised."
        }
    }
    
    for key, value in mapping.items():
        if prediction.lower().replace(" ", "_") == key.lower():
            return value
    
    # Fallback substring matching
    if "Insufficient" in prediction:
        return mapping["Insufficient_Weight"]
    elif "Normal" in prediction:
        return mapping["Normal_Weight"]
    elif "Overweight" in prediction:
        return mapping["Overweight_Level_I"]
    elif "Obesity" in prediction:
        return mapping["Obesity_Type_I"]
        
    return {
        "risk_level": "Unknown Risk",
        "class_css": "bmi-box",
        "recommendation": "Consult a healthcare professional for more information."
    }

def calculate_bmi(weight, height):
    if height > 0:
        return weight / (height ** 2)
    return 0.0

def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25.0:
        return "Normal Weight"
    elif bmi < 30.0:
        return "Overweight"
    else:
        return "Obese"


# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<h2 class="styled-heading"><i class="fa-solid fa-book-medical icon-spacing" style="color: #4f46e5;"></i> Project Outline</h2>', unsafe_allow_html=True)
    st.info(
        "**Obesity / Health Risk Predictor**\n\n"
        "A machine learning application that predicts a user's obesity and health risk category based on simple daily lifestyle traits."
    )
    
    st.markdown("---")
    st.markdown('<h3 class="styled-subheading"><i class="fa-solid fa-list-check icon-spacing" style="color: #10b981;"></i> Instructions</h3>', unsafe_allow_html=True)
    st.markdown(
        "1. Fill out your personal details in the main form.\n"
        "2. Adjust your lifestyle habits using the sliders and dropdowns.\n"
        "3. Click on **Predict Health Risk** to see your results!"
    )
    
    st.markdown("---")
    st.caption("Developed using Python, Machine Learning & Streamlit.")


# --- MAIN APP LAYOUT ---

# 1. Hero / Intro Section
st.markdown('<h1 class="styled-heading" style="text-align: center; margin-bottom: 20px;"><i class="fa-solid fa-heart-pulse icon-spacing" style="color: #e63946;"></i> Obesity / Health Risk Predictor</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.1rem; color: #4b5563; margin-bottom: 30px;'>Predict your potential obesity category and discover your health risk level based on personal health and lifestyle parameters.</p>", unsafe_allow_html=True)

st.warning("**Disclaimer:** This application is NOT a medical diagnosis tool. It is intended for educational and informational purposes only. Always consult a healthcare professional for medical advice.", icon="⚠️")
st.markdown("---")

# 2. User Input Form
st.markdown('<h2 class="styled-heading"><i class="fa-solid fa-user-pen icon-spacing" style="color: #3b82f6;"></i> Enter Your Details</h2>', unsafe_allow_html=True)

with st.form("health_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        gender = st.selectbox("Gender", options=["Male", "Female"], help="Biological gender.")
        age = st.number_input("Age (years)", min_value=1.0, max_value=120.0, value=25.0, step=1.0)
        height = st.number_input("Height (meters)", min_value=0.5, max_value=2.5, value=1.70, step=0.01, help="Your height in meters (e.g., 1.70).")
        weight = st.number_input("Weight (kilograms)", min_value=10.0, max_value=300.0, value=70.0, step=0.5, help="Your body weight in kilograms.")
        
        family_history_with_overweight = st.selectbox(
            "Family History of Overweight", 
            options=["yes", "no"], 
            help="Has any family member suffered or suffers from overweight?"
        )

    with col2:
        st.subheader("Lifestyle Habits")
        
        favc = st.selectbox(
            "Frequent consumption of high caloric food (FAVC)", 
            options=["yes", "no"], 
            help="Do you eat high caloric food frequently?"
        )
        
        fcvc = st.slider(
            "Frequency of consumption of vegetables (FCVC)", 
            min_value=1.0, max_value=3.0, value=2.0, step=1.0, 
            help="1 = Never, 2 = Sometimes, 3 = Always"
        )
        
        ncp = st.slider(
            "Number of main meals per day (NCP)", 
            min_value=1.0, max_value=4.0, value=3.0, step=1.0, 
            help="How many main meals do you have daily? 1 = Between 1 & 2, 2 = Three, 3 = More than three etc."
        )
        
        smoke = st.selectbox(
            "Do you smoke? (SMOKE)", 
            options=["yes", "no"], 
            help="Do you smoke regularly?"
        )
        
        mtrans = st.selectbox(
            "Transportation Method (MTRANS)", 
            options=["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"], 
            help="What is your main method of transportation?"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submit_button = st.form_submit_button("Predict Health Risk", type="primary", use_container_width=True)

# 3. Prediction & Output
if submit_button:
    # Map categoricals to their expected LabelEncoded integers
    mapping_gender = {"Female": 0, "Male": 1}
    mapping_yes_no = {"no": 0, "yes": 1}
    mapping_mtrans = {
        "Automobile": 0,
        "Bike": 1,
        "Motorbike": 2,
        "Public_Transportation": 3,
        "Walking": 4
    }
    
    # Prepare the input DataFrame ensuring columns exactly match requirement
    input_data = pd.DataFrame([{
        "Gender": mapping_gender.get(gender, 1),
        "Age": age,
        "Height": height,
        "Weight": weight,
        "family_history": mapping_yes_no.get(family_history_with_overweight, 0),
        "FAVC": mapping_yes_no.get(favc, 0),
        "FCVC": fcvc,
        "NCP": ncp,
        "SMOKE": mapping_yes_no.get(smoke, 0),
        "MTRANS": mapping_mtrans.get(mtrans, 3)
    }])
    
    model, error = load_model()
    
    if error:
        st.error(error)
    else:
        try:
            # Predict
            prediction_array = model.predict(input_data)
            raw_val = prediction_array[0]
            
            # Map Prediction (handles int → string → risk info)
            risk_info = get_risk_mapping(raw_val)
            
            # Get the readable label for display
            class_labels = {
                0: "Insufficient Weight",
                1: "Normal Weight",
                2: "Obesity Type I",
                3: "Obesity Type II",
                4: "Obesity Type III",
                5: "Overweight Level I",
                6: "Overweight Level II"
            }
            predicted_class = class_labels.get(int(raw_val), str(raw_val))
            
            st.markdown("---")
            st.markdown('<h2 class="styled-heading"><i class="fa-solid fa-bullseye icon-spacing" style="color: #8b5cf6;"></i> Prediction Results</h2>', unsafe_allow_html=True)
            
            # Display Result Box
            st.markdown(f"""
                <div class="result-box {risk_info['class_css']}">
                    <h2 style="margin: 0; padding-bottom: 10px; color: inherit;">{predicted_class}</h2>
                    <h4 style="margin: 0; color: inherit;">Risk Level: {risk_info['risk_level']}</h4>
                    <hr style="border-top: 1px solid currentColor; opacity: 0.3;">
                    <p style="font-size: 1.1em; font-weight: 500;">{risk_info['recommendation']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # 4. Optional BMI Section
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<h3 class="styled-subheading"><i class="fa-solid fa-ruler-combined icon-spacing" style="color: #f59e0b;"></i> BMI Insight (Optional)</h3>', unsafe_allow_html=True)
            
            bmi_value = calculate_bmi(weight, height)
            bmi_cat = get_bmi_category(bmi_value)
            
            st.markdown(f"""
                <div class="bmi-box">
                    <h3 style="margin: 0;">Your BMI: {bmi_value:.1f}</h3>
                    <p style="margin: 5px 0 0 0; font-size: 1.1em;">Category: <b>{bmi_cat}</b></p>
                    <small><i>Note: BMI is a standard mathematical calculation (Weight / Height²) and may not reflect individual body composition fully.</i></small>
                </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.info("Check if the input categories provided match exactly what your model pipeline expects during training (e.g. Yes vs yes).")
