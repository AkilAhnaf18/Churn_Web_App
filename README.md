# Customer Churn Predictor
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

## 🚀 Live Demo
<a href="https://akilahnaf18-churn-web-app.streamlit.app/" target="_blank">👉 Try the app here</a>

---

## Overview
An interactive web app that predicts whether a telecom customer is likely to 
churn based on their account details. Built on top of a trained Logistic 
Regression pipeline from the Customer Churn Prediction project.

Enter a customer's details, hit **Predict Churn**, and instantly get:
- A churn probability score
- A risk level (Low / Medium / High)
- Key risk factors driving the prediction

---

## Demo
| Risk Level | Churn Probability | Example Customer |
|------------|------------------|------------------|
| 🟢 Low Risk | < 40% | Long tenure, two year contract, DSL |
| 🟡 Medium Risk | 40% - 70% | Mid tenure, one year contract |
| 🔴 High Risk | > 70% | New customer, fiber optic, month-to-month, electronic check |

---

## How It Works
1. User inputs customer details (tenure, contract type, internet service etc.)
2. App builds a feature vector matching the original training data format
3. Trained sklearn Pipeline handles scaling and prediction automatically
4. Model returns churn probability and risk classification

---

## Features
- Real time churn probability prediction
- Color coded risk levels (Low / Medium / High)
- Key risk factor summary after each prediction
- Clean two column layout for easy data entry
- Deployed and accessible from any device

---

## Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| Streamlit | Web app framework |
| scikit-learn | ML pipeline + prediction |
| pandas | Input data handling |
| joblib | Model loading |

---

## Run Locally
```bash
# Clone the repo
git clone https://github.com/AkilAhnaf18/Churn_Web_App.git
cd Churn_Web_App

# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app.py
```

---

## 💡 Usage Tip
Total Charges should roughly equal Tenure × Monthly Charges.
Example: 12 months × $65/month = $780 total charges.

---

## Model Details
The underlying model is a tuned Logistic Regression Pipeline trained on the 
Telco Customer Churn dataset (7,043 customers, 30 features).

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.834 |
| Churn Recall | 80% |
| CV Mean AUC | 0.846 |

Full model development notebook → <a href="https://github.com/AkilAhnaf18/Customer_Churn_Project" target="_blank">Customer Churn Prediction</a>

---

## Author
**Akil Ahnaf**
