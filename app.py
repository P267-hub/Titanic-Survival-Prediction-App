import streamlit as st
import pandas as pd
import numpy as np
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Titanic ML App", layout="wide")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/titanic.csv")

df = load_data()

# Load model
model = pickle.load(open("titanic_model.pkl", "rb"))

# Sidebar for navigation
st.sidebar.title("⚓ Titanic App Navigation")
page = st.sidebar.radio("Go to", ["📊 EDA & Graphs", "🚢 Survival Prediction"])

if page == "📊 EDA & Graphs":
    st.title("📊 Titanic Dataset EDA")

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    st.write("### Survival Count")
    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Survived", ax=ax)
    st.pyplot(fig)

    st.write("### Survival by Gender")
    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Sex", hue="Survived", ax=ax)
    st.pyplot(fig)

    st.write("### Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Age'], kde=True, bins=30, ax=ax)
    st.pyplot(fig)

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

elif page == "🚢 Survival Prediction":
    st.title("🚢 Titanic Survival Prediction")

    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 0, 100, 25)
    sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
    parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
    fare = st.slider("Fare Paid", 0.0, 500.0, 50.0)
    embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

    sex = 1 if sex == "male" else 0
    embarked = {"C": 0, "Q": 1, "S": 2}[embarked]

    if st.button("Predict Survival"):
        features = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])
        prediction = model.predict(features)[0]
        if prediction == 1:
            st.success("🎉 The passenger would have SURVIVED!")
        else:
            st.error("☠️ The passenger would NOT have survived.")
