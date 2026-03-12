# Obesity / Health Risk Predictor 🩺

A machine learning-powered web application built with Streamlit that predicts a user's obesity category and health risk level based on personal and lifestyle parameters.

## Overview
This application takes user inputs such as age, weight, height, and various lifestyle habits (like eating habits and transportation methods) and feeds them into a pre-trained Machine Learning pipeline (`obesity_pipeline.pkl`). It then displays the predicted health risk category, a simplified risk level (Low, Moderate, High), and actionable health recommendations.

## Features
- **Modern User Interface**: A clean, responsive, and wide-layout Streamlit application with a dedicated sidebar.
- **Categorical & Numerical Variables**: Dynamically handles features exactly as expected by the trained model.
- **Instant Risk Assessment**: Outputs the predicted Obesity level alongside aggregated risk buckets (Low/Moderate/High).
- **BMI Calculator**: As an additional insight, calculates user BMI mathematically and provides a standard category.
- **Error Handling**: Graceful fallback if the expected model file is missing or if prediction errors occur.

## How to Run Locally

### Prerequisites
Make sure you have Python 3.8+ installed.

1. **Clone or download this repository/folder.**
2. **Ensure your model is in the root directory:**
   Place your trained model file (`obesity_pipeline.pkl`) in the same folder as `app.py`.
3. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
5. **Open in Browser:**
   The application will automatically pop up in your default web browser at `http://localhost:8501`.

## Features Required by Model
The model accurately maps input to output provided the following DataFrame columns are passed:
`Gender`, `Age`, `Height`, `Weight`, `family_history`, `FAVC`, `FCVC`, `NCP`, `SMOKE`, `MTRANS`

> **Disclaimer:** This app is designed for educational purposes only and should not be used as a medical diagnosis tool.
