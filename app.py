import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = "titanic_model.pkl"
    feature_path = "feature_columns.pkl"

    if not os.path.exists(model_path):
        st.error("Model file not found: titanic_model.pkl")
        st.stop()

    if not os.path.exists(feature_path):
        st.error("Feature columns file not found: feature_columns.pkl")
        st.stop()

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    with open(feature_path, "rb") as file:
        feature_columns = pickle.load(file)

    return model, feature_columns


model, feature_columns = load_model()

st.title("🚢 Titanic Survival Prediction")

st.markdown(
    """
    This machine learning web app predicts whether a passenger would have survived 
    the Titanic disaster based on passenger details such as class, age, gender, fare, 
    family members, and embarkation port.
    """
)

st.info("Model Used: Logistic Regression")

st.sidebar.title("About Project")
st.sidebar.write(
    """
    **Project:** Titanic Survival Prediction  
    **Dataset:** Kaggle Titanic Dataset  
    **Algorithm:** Logistic Regression  
    **Libraries:** Pandas, Scikit-learn, Matplotlib, Streamlit
    """
)

st.subheader("Enter Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        options=[1, 2, 3],
        format_func=lambda x: f"{x} Class"
    )

    age = st.slider(
        "Age",
        min_value=1,
        max_value=100,
        value=25
    )

    sibsp = st.number_input(
        "Number of Siblings/Spouses Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

with col2:
    gender = st.selectbox(
        "Gender",
        options=["Male", "Female"]
    )

    parch = st.number_input(
        "Number of Parents/Children Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        max_value=600.0,
        value=32.0,
        step=1.0
    )

embarked = st.selectbox(
    "Embarked Port",
    options=["S", "C", "Q"],
    format_func=lambda x: {
        "S": "Southampton",
        "C": "Cherbourg",
        "Q": "Queenstown"
    }[x]
)

if st.button("Predict Survival"):
    sex_male = 1 if gender == "Male" else 0
    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    input_data = {
        "Pclass": pclass,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Sex_male": sex_male,
        "Embarked_Q": embarked_Q,
        "Embarked_S": embarked_S
    }

    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    survival_percentage = probability * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("The passenger is likely to have Survived.")
    else:
        st.error("The passenger is likely to have Not Survived.")

    st.write(f"Survival Probability: **{survival_percentage:.2f}%**")
    st.progress(int(survival_percentage))

    if survival_percentage >= 70:
        st.info("Survival Chance Category: High")
    elif survival_percentage >= 40:
        st.warning("Survival Chance Category: Medium")
    else:
        st.error("Survival Chance Category: Low")

    with st.expander("View Processed Model Input"):
        st.dataframe(input_df, use_container_width=True)

st.markdown("---")
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Accuracy", "81.00%")

with col2:
    st.markdown("**Algorithm**")
    st.write("Logistic Regression")

with col3:
    st.metric("Dataset Rows", "891")

st.write(
    """
    The model was trained using cleaned Titanic passenger data with selected features 
    such as passenger class, age, gender, fare, family members, and embarkation port.
    """
)

st.subheader("Project Workflow")

st.markdown(
    """
    1. Loaded Titanic dataset from Kaggle  
    2. Handled missing values in Age and Embarked columns  
    3. Removed unnecessary columns such as Cabin, Ticket, Name, and PassengerId  
    4. Converted categorical values into numerical format  
    5. Split data into training and testing sets  
    6. Trained Logistic Regression model  
    7. Evaluated model using accuracy, confusion matrix, and classification report  
    8. Built Streamlit web app for real-time prediction  
    """
)

st.subheader("Model Limitation")
st.write(
    """
    This prediction is based on historical Titanic passenger data and a Logistic Regression model.
    The result should be understood as an educational machine learning prediction, not a real-world survival guarantee.
    """
)
