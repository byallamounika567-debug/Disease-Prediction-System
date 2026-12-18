# Disease-Prediction-System
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥"
)

st.title("🏥 Disease Prediction System")
st.write("Educational symptom classification demo")

# Sample educational dataset
data = {
    "fever":       [1, 1, 0, 0, 1, 0],
    "cough":       [1, 1, 0, 0, 0, 1],
    "headache":    [1, 0, 1, 0, 1, 0],
    "fatigue":     [1, 1, 1, 0, 0, 1],
    "sore_throat": [1, 1, 0, 1, 0, 0],
    "category": [
        "Category A",
        "Category A",
        "Category B",
        "Category C",
        "Category B",
        "Category C"
    ]
}

df = pd.DataFrame(data)

X = df.drop("category", axis=1)
y = df["category"]

# Train Machine Learning model
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# User input
st.subheader("Select Symptoms")

symptoms = {}

for symptom in X.columns:
    symptoms[symptom] = st.checkbox(
        symptom.replace("_", " ").title()
    )

if st.button("Analyze Symptoms"):

    if not any(symptoms.values()):
        st.warning("Please select at least one symptom.")

    else:
        input_data = pd.DataFrame(
            [[int(symptoms[s]) for s in X.columns]],
            columns=X.columns
        )

        prediction = model.predict(input_data)[0]

        st.subheader("Analysis Result")

        st.success(
            f"Demonstration category: {prediction}"
        )

        st.info(
            "This result is generated from a tiny "
            "demonstration dataset. It does not identify "
            "a real disease or provide a diagnosis."
        )

        st.warning(
            "Consult a qualified healthcare professional "
            "for medical advice."
        )
