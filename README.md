# 🚢 Titanic Survival Prediction + EDA

This Streamlit app predicts Titanic survival **and** provides Exploratory Data Analysis (EDA) with graphs.

## 📊 Features
- Interactive EDA (count plots, histograms, heatmaps)
- Logistic Regression model for prediction
- Sidebar navigation between EDA & Prediction

## ⚡ How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📂 Files
- `app.py` → Streamlit UI (EDA + Prediction)
- `train_model.py` → Train Logistic Regression model & save as pickle
- `titanic_model.pkl` → Trained model
- `data/titanic.csv` → Dataset (add your Titanic dataset here)
