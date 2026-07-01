import streamlit as st
import pandas as pd
import sqlite3
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Churn Analysis", layout="wide")

@st.cache_data
def load_data():
    conn = sqlite3.connect("churn.db")
    df = pd.read_sql("SELECT * FROM clients", conn)
    conn.close()
    return df

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("columns.pkl", "rb") as f:
        columns = pickle.load(f)
    return model, columns

df = load_data()
model, model_columns = load_model()

st.title("Analyse et Prediction du Churn Client")

tab1, tab2, tab3 = st.tabs(["Vue d'ensemble", "Analyse detaillee", "Simulateur de prediction"])

with tab1:
    col1, col2, col3 = st.columns(3)
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    col1.metric("Taux de churn", f"{churn_rate:.1f}%")
    col2.metric("Nombre de clients", len(df))
    col3.metric("Facture mensuelle moyenne", f"{df['MonthlyCharges'].mean():.2f} EUR")

    fig, ax = plt.subplots()
    df["Churn"].value_counts().plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Repartition Churn / Non-Churn")
    st.pyplot(fig)

with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="Contract", hue="Churn", ax=ax)
        ax.set_title("Churn par type de contrat")
        plt.xticks(rotation=15)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x="Churn", y="tenure", ax=ax)
        ax.set_title("Anciennete (mois) vs Churn")
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df, x="PaymentMethod", hue="Churn", ax=ax)
    ax.set_title("Churn par methode de paiement")
    plt.xticks(rotation=20)
    st.pyplot(fig)

with tab3:
    st.subheader("Predire le risque de churn d'un client")

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure = st.slider("Anciennete (mois)", 0, 72, 12)
        monthly_charges = st.slider("Facture mensuelle (EUR)", 18, 120, 70)
        contract = st.selectbox("Type de contrat", ["Month-to-month", "One year", "Two year"])

    with col2:
        internet_service = st.selectbox("Service internet", ["DSL", "Fiber optic", "No"])
        payment_method = st.selectbox("Methode de paiement",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        senior = st.selectbox("Senior citizen", ["Non", "Oui"])

    with col3:
        partner = st.selectbox("A un partenaire", ["Oui", "Non"])
        dependents = st.selectbox("A des personnes a charge", ["Oui", "Non"])
        paperless = st.selectbox("Facturation dematerialisee", ["Oui", "Non"])

    if st.button("Predire"):
        input_dict = dict.fromkeys(model_columns, 0)

        input_dict["tenure"] = tenure
        input_dict["MonthlyCharges"] = monthly_charges
        input_dict["TotalCharges"] = monthly_charges * max(tenure, 1)

        if f"Contract_{contract}" in input_dict:
            input_dict[f"Contract_{contract}"] = 1
        if f"InternetService_{internet_service}" in input_dict:
            input_dict[f"InternetService_{internet_service}"] = 1
        if f"PaymentMethod_{payment_method}" in input_dict:
            input_dict[f"PaymentMethod_{payment_method}"] = 1

        input_dict["SeniorCitizen"] = 1 if senior == "Oui" else 0
        if "Partner_Yes" in input_dict:
            input_dict["Partner_Yes"] = 1 if partner == "Oui" else 0
        if "Dependents_Yes" in input_dict:
            input_dict["Dependents_Yes"] = 1 if dependents == "Oui" else 0
        if "PaperlessBilling_Yes" in input_dict:
            input_dict["PaperlessBilling_Yes"] = 1 if paperless == "Oui" else 0

        input_df = pd.DataFrame([input_dict])[model_columns]

        proba = model.predict_proba(input_df)[0][1]
        prediction = model.predict(input_df)[0]

        st.markdown("---")
        if prediction == 1:
            st.error(f"Risque de churn eleve - probabilite estimee : {proba*100:.1f}%")
        else:
            st.success(f"Risque de churn faible - probabilite estimee : {proba*100:.1f}%")