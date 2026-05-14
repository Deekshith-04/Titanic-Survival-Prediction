# Titanic Survival Prediction

A machine learning web application that predicts whether a passenger would have survived the Titanic disaster based on passenger details such as class, age, gender, fare, family members, and embarkation port.

This project uses the Titanic dataset from Kaggle and applies Logistic Regression for binary classification.

---

## Project Overview

The main objective of this project is to build a machine learning model that predicts passenger survival using historical Titanic passenger data.

The project includes:

- Data loading and exploration
- Data cleaning
- Feature selection
- Categorical data encoding
- Model training using Logistic Regression
- Model evaluation
- Streamlit web application for real-time prediction

---

## Live Demo

https://titanic-survival-prediction-04.streamlit.app/

## Dataset

The dataset used in this project is the famous Titanic dataset from Kaggle.

Dataset files used:

- `train.csv`
- `test.csv`
- `gender_submission.csv`

Main columns in the dataset:

| Column | Description |
|---|---|
| PassengerId | Unique passenger ID |
| Survived | Survival status, 0 = Not Survived, 1 = Survived |
| Pclass | Passenger class |
| Name | Passenger name |
| Sex | Gender |
| Age | Age of passenger |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Ticket | Ticket number |
| Fare | Ticket fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation |

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pickle

---

## Machine Learning Algorithm

The model used in this project is:

- Logistic Regression

Logistic Regression is used because this is a binary classification problem where the target variable has two possible outcomes:

- Survived
- Not Survived

---

## Data Cleaning

The following cleaning steps were performed:

- Filled missing `Age` values using median age
- Filled missing `Embarked` values using the most frequent value
- Removed unnecessary columns:
  - `PassengerId`
  - `Name`
  - `Ticket`
  - `Cabin`
- Converted categorical columns into numerical format using one-hot encoding

---

## Features Used for Training

The final features used for model training were:

- Pclass
- Age
- SibSp
- Parch
- Fare
- Sex_male
- Embarked_Q
- Embarked_S

Target variable:

- Survived

---

## Model Performance

The Logistic Regression model achieved an accuracy of approximately:

```text
81.00%
