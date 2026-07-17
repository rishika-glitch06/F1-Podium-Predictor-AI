# 🏎️ F1 Podium Predictor AI

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-red?style=for-the-badge)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-success?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

# 🏎️ F1 Podium Predictor AI

An end-to-end **Machine Learning + Explainable AI (XAI)** project that predicts whether a Formula 1 driver is likely to finish on the podium using historical Formula 1 race data.

The application is built using **Python, XGBoost, SHAP, Plotly and Streamlit** to provide interactive predictions along with model explainability.

---

# ✨ Features

- 🏁 Podium Prediction
- 🤖 XGBoost Machine Learning Model
- 🧠 Explainable AI using SHAP
- 📈 Interactive Plotly Visualizations
- 📄 PDF Prediction Report
- 📚 Prediction History
- 📥 CSV Export
- 📊 Feature Importance Analysis
- 🌙 Modern Streamlit Dashboard

---

# 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- SHAP
- Plotly
- Streamlit
- Joblib
- ReportLab

---

# 📂 Project Structure

```text
F1-Podium-Predictor-AI
│
├── dashboard
│   ├── app.py
│   ├── charts.py
│   ├── report.py
│   ├── utils.py
│   └── style.css
│
├── models
│   ├── f1_model.pkl
│   └── shap_summary.png
│
├── data
│
├── assets
│   ├── dashboard.png
│   ├── dashboard2.png
│   ├── dashboard3.png
│   ├── dashboard4.png
│   ├── dashboard5.png
│   ├── dashboard6.png
│   ├── dashboard7.png
│   ├── prediction.png
│   └── shap.png
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 🤖 Machine Learning Model

| Property | Value |
|----------|-------|
| Algorithm | XGBoost |
| Task | Binary Classification |
| Target | Podium Finish |
| Explainability | SHAP |
| Dashboard | Streamlit |

---

# 📸 Dashboard Walkthrough

## 🏠 Home Dashboard

![Dashboard](assets/dashboard.png)

---

## ⚙️ Race Configuration

![Dashboard](assets/dashboard2.png)

---

## 🤖 Model Information

![Dashboard](assets/dashboard3.png)

---

## 📊 Feature Importance

![Dashboard](assets/dashboard4.png)

---

## 📈 Model Performance

![Dashboard](assets/dashboard5.png)

---

## 📚 Prediction History

![Dashboard](assets/dashboard6.png)

---

## ℹ️ Project Overview

![Dashboard](assets/dashboard7.png)

---

# 🏁 Prediction Result

The trained XGBoost model predicts whether a driver is likely to finish on the podium while displaying prediction confidence and interactive visualizations.

![Prediction](assets/prediction.png)

---

# 🧠 Explainable AI (SHAP)

The project uses SHAP (SHapley Additive exPlanations) to explain model predictions and highlight the impact of each feature on the final decision.

![SHAP](assets/shap.png)

---

# 🚀 Installation

```bash
git clone https://github.com/YOUR_USERNAME/F1-Podium-Predictor-AI.git

cd F1-Podium-Predictor-AI

pip install -r requirements.txt

streamlit run dashboard/app.py
```

---

# 🎯 Future Improvements

- Live Formula 1 API Integration
- Driver Comparison Dashboard
- Circuit Performance Analysis
- Weather-based Prediction
- Team Strategy Recommendation
- Deep Learning Models

---

# 👩‍💻 Author

## **Rishika Kumari**

**B.Tech CSE (Data Science)**

Machine Learning • Explainable AI • Data Analytics

GitHub: https://github.com/rishika-glitch06

LinkedIn: https://www.linkedin.com/in/rishika-kumari-97365028a?

---

## ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.