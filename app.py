
import os
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LOGISTIC_PATH = os.path.join(BASE_DIR, "logistic_model.pkl")
RF_PATH = os.path.join(BASE_DIR, "rf_model.pkl")
X_TEST_PATH = os.path.join(BASE_DIR, "X_test.pkl")
Y_TEST_PATH = os.path.join(BASE_DIR, "y_test.pkl")
DB_PATH = os.path.join(BASE_DIR, "customer_churn.db")


# =====================================================
# 2. LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():
    logistic_model = joblib.load(LOGISTIC_PATH)
    rf_model = joblib.load(RF_PATH)
    return logistic_model, rf_model


# =====================================================
# 3. SQLITE DATABASE
# =====================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customerID TEXT UNIQUE NOT NULL,
            gender TEXT,
            SeniorCitizen INTEGER,
            Partner TEXT,
            Dependents TEXT,
            tenure INTEGER,
            PhoneService TEXT,
            MultipleLines TEXT,
            InternetService TEXT,
            OnlineSecurity TEXT,
            OnlineBackup TEXT,
            DeviceProtection TEXT,
            TechSupport TEXT,
            StreamingTV TEXT,
            StreamingMovies TEXT,
            Contract TEXT,
            PaperlessBilling TEXT,
            PaymentMethod TEXT,
            MonthlyCharges REAL,
            TotalCharges REAL,
            predicted_churn TEXT,
            churn_probability REAL,
            model_used TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_customer(customer, prediction, probability, model_name):
    customer_data = customer.iloc[0].to_dict()

    fields = [
        "customerID", "gender", "SeniorCitizen", "Partner",
        "Dependents", "tenure", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges"
    ]

    values = [
        customer_data.get(field) for field in fields
    ]

    values.extend([
        str(prediction),
        float(probability),
        model_name
    ])

    update_fields = [
        field for field in fields if field != "customerID"
    ]
    update_fields.extend([
        "predicted_churn",
        "churn_probability",
        "model_used"
    ])

    update_query = ", ".join(
        [f"{field}=excluded.{field}" for field in update_fields]
    )

    placeholders = ", ".join(["?"] * len(values))

    query = f"""
        INSERT INTO customers (
            {", ".join(fields)},
            predicted_churn,
            churn_probability,
            model_used
        )
        VALUES ({placeholders})
        ON CONFLICT(customerID)
        DO UPDATE SET {update_query}
    """

    conn = get_connection()
    conn.execute(query, values)
    conn.commit()
    conn.close()


def get_all_customers():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM customers ORDER BY record_id DESC",
        conn
    )
    conn.close()
    return df


# Create database automatically when app starts
init_db()


# =====================================================
# 4. LOAD TEST DATA
# =====================================================

@st.cache_data
def load_test_data():
    if os.path.exists(X_TEST_PATH) and os.path.exists(Y_TEST_PATH):
        X_test = joblib.load(X_TEST_PATH)
        y_test = joblib.load(Y_TEST_PATH)
        return X_test, y_test

    return None, None


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_positive_index(model):
    classes = list(model.classes_)

    for label in ["Yes", 1, "1", True]:
        if label in classes:
            return classes.index(label)

    raise ValueError(
        f"Positive churn class 'Yes' not found. Model classes: {classes}"
    )


def get_churn_probability(model, X):
    probabilities = model.predict_proba(X)
    positive_index = get_positive_index(model)
    return probabilities[:, positive_index]


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = get_churn_probability(model, X_test)

    y_true = (pd.Series(y_test).astype(str).values == "Yes").astype(int)
    y_pred = (pd.Series(predictions).astype(str).values == "Yes").astype(int)

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities)
    }

    return results, y_true, y_pred, probabilities


# =====================================================
# 6. LOAD MODELS
# =====================================================

try:
    logistic_model, rf_model = load_models()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Customer Churn AI")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Prediction",
        "Model Evaluation",
        "Model Comparison",
        "Feature Importance",
        "SHAP Explainability",
        "Customer Records",
        "About Project"
    ]
)


# =====================================================
# 8. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.title("📊 Customer Churn Prediction Dashboard")

    st.write(
        "This dashboard predicts whether a customer is likely "
        "to leave a telecom service using Machine Learning."
    )

    customers = get_all_customers()

    total_customers = len(customers)

    if total_customers > 0:
        churned = (
            customers["predicted_churn"].astype(str) == "Yes"
        ).sum()

        retained = total_customers - churned
        churn_rate = (churned / total_customers) * 100
    else:
        churned = 0
        retained = 0
        churn_rate = 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Predicted Churn", int(churned))
    col3.metric("Predicted Retained", int(retained))
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    st.subheader("Available Machine Learning Models")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Logistic Regression**")
        st.write("Used for binary customer churn classification.")

    with col2:
        st.success("**Random Forest**")
        st.write("Uses multiple decision trees to predict churn.")


# =====================================================
# 9. CUSTOMER PREDICTION
# =====================================================

elif page == "Customer Prediction":

    st.title("🔍 Customer Churn Prediction")

    st.write("Enter customer information to predict churn.")

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        with col1:
            customerID = st.text_input(
                "Customer ID",
                value="NEW-0001"
            )

            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            SeniorCitizen = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            Partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            Dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=100,
                value=12
            )

            PhoneService = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            InternetService = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            TechSupport = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            StreamingTV = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            StreamingMovies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            Contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            PaperlessBilling = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            PaymentMethod = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            MonthlyCharges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

            TotalCharges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        model_choice = st.selectbox(
            "Select Machine Learning Model",
            ["Logistic Regression", "Random Forest"]
        )

        submitted = st.form_submit_button(
            "Predict Customer Churn"
        )

    if submitted:

        if not customerID.strip():
            st.error("Please enter a Customer ID.")

        else:
            customer_data = {
                "customerID": customerID.strip(),
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges
            }

            try:
                selected_model = (
                    logistic_model
                    if model_choice == "Logistic Regression"
                    else rf_model
                )

                # Match the exact training feature order
                expected_columns = list(
                    selected_model.feature_names_in_
                )

                customer = pd.DataFrame([customer_data])
                customer = customer[expected_columns]

                prediction = selected_model.predict(customer)[0]

                probability = get_churn_probability(
                    selected_model, customer
                )[0]

                st.divider()
                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                with col1:
                    if str(prediction) == "Yes":
                        st.error("⚠️ Customer is likely to churn.")
                    else:
                        st.success("✅ Customer is likely to stay.")

                with col2:
                    st.metric(
                        "Churn Probability",
                        f"{probability * 100:.2f}%"
                    )

                st.progress(float(probability))

                # Save prediction in SQLite
                save_customer(
                    customer,
                    prediction,
                    probability,
                    model_choice
                )

                st.success(
                    "Customer prediction saved in SQLite database."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.warning(
                    "Check that the input columns and category values "
                    "match those used during model training. Your current "
                    "model also includes customerID; an unseen ID may "
                    "cause an encoding issue."
                )


# =====================================================
# 10. MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    X_test, y_test = load_test_data()

    if X_test is None:
        st.warning(
            "X_test.pkl and y_test.pkl are missing. "
            "Export your test split from the training notebook."
        )

    else:
        model_choice = st.selectbox(
            "Select Model",
            ["Logistic Regression", "Random Forest"]
        )

        selected_model = (
            logistic_model
            if model_choice == "Logistic Regression"
            else rf_model
        )

        try:
            expected_columns = list(
                selected_model.feature_names_in_
            )
            X_eval = X_test[expected_columns]

            results, y_true, y_pred, probabilities = evaluate_model(
                selected_model, X_eval, y_test
            )

            col1, col2, col3, col4, col5 = st.columns(5)

            col1.metric("Accuracy", f"{results['Accuracy']:.3f}")
            col2.metric("Precision", f"{results['Precision']:.3f}")
            col3.metric("Recall", f"{results['Recall']:.3f}")
            col4.metric("F1 Score", f"{results['F1 Score']:.3f}")
            col5.metric("ROC-AUC", f"{results['ROC-AUC']:.3f}")

            st.divider()

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(y_true, y_pred)

            fig, ax = plt.subplots()
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"],
                ax=ax
            )

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Classification Report")

            report = classification_report(
                y_true,
                y_pred,
                target_names=["No Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose(),
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Evaluation error: {e}")


# =====================================================
# 11. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.title("⚖️ Model Comparison")

    X_test, y_test = load_test_data()

    if X_test is None:
        st.warning("Test data files are not available.")

    else:
        try:
            logistic_columns = list(
                logistic_model.feature_names_in_
            )
            rf_columns = list(
                rf_model.feature_names_in_
            )

            logistic_results, _, _, _ = evaluate_model(
                logistic_model,
                X_test[logistic_columns],
                y_test
            )

            rf_results, _, _, _ = evaluate_model(
                rf_model,
                X_test[rf_columns],
                y_test
            )

            comparison = pd.DataFrame(
                [logistic_results, rf_results],
                index=["Logistic Regression", "Random Forest"]
            )

            st.dataframe(
                comparison.style.format("{:.3f}"),
                use_container_width=True
            )

            st.subheader("Performance Comparison")

            st.bar_chart(comparison.T)

            best_model = comparison["F1 Score"].idxmax()

            st.success(
                f"Better model by F1-score: {best_model}"
            )

        except Exception as e:
            st.error(f"Comparison error: {e}")


# =====================================================
# 12. RANDOM FOREST FEATURE IMPORTANCE
# =====================================================

elif page == "Feature Importance":

    st.title("🌳 Feature Importance")

    try:
        preprocessor = rf_model.named_steps["preprocessor"]
        rf_classifier = rf_model.named_steps["model"]

        feature_names = preprocessor.get_feature_names_out()
        importance = rf_classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(20)

        st.write(
            "These features had the highest importance "
            "in the Random Forest model."
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            ax=ax
        )

        ax.set_title("Top 20 Important Features")
        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:
        st.error(f"Feature importance error: {e}")


# =====================================================
# 13. SHAP EXPLAINABILITY
# =====================================================

elif page == "SHAP Explainability":

    st.title("🧠 SHAP Explainability")

    st.write(
        "SHAP helps explain how different customer features "
        "influence the Random Forest model's predictions."
    )

    X_test, y_test = load_test_data()

    if X_test is None:
        st.warning("Test data files are not available.")

    else:
        try:
            import shap

            preprocessor = rf_model.named_steps["preprocessor"]
            rf_classifier = rf_model.named_steps["model"]

            X_sample = X_test[
                list(rf_model.feature_names_in_)
            ].head(50)

            X_transformed = preprocessor.transform(X_sample)

            if hasattr(X_transformed, "toarray"):
                X_transformed = X_transformed.toarray()

            feature_names = preprocessor.get_feature_names_out()

            explainer = shap.TreeExplainer(rf_classifier)
            shap_values = explainer.shap_values(X_transformed)

            # Support common SHAP output formats
            if isinstance(shap_values, list):
                positive_index = get_positive_index(rf_model)
                plot_values = shap_values[positive_index]
            elif getattr(shap_values, "ndim", 0) == 3:
                positive_index = get_positive_index(rf_model)
                plot_values = shap_values[:, :, positive_index]
            else:
                plot_values = shap_values

            st.subheader("SHAP Summary Plot")

            fig = plt.figure()
            shap.summary_plot(
                plot_values,
                X_transformed,
                feature_names=feature_names,
                show=False
            )
            st.pyplot(fig, bbox_inches="tight")
            plt.close(fig)

            st.caption(
                "The plot shows which transformed features influence "
                "the model and in which direction."
            )

        except Exception as e:
            st.error(f"SHAP explanation error: {e}")
            st.info(
                "SHAP output can differ across library versions. "
                "The other dashboard pages can still work independently."
            )


# =====================================================
# 14. CUSTOMER RECORDS
# =====================================================

elif page == "Customer Records":

    st.title("🗄️ Customer Records - SQLite Database")

    customers = get_all_customers()

    if customers.empty:
        st.info(
            "No customer records found. Make a prediction first "
            "to save a customer record."
        )

    else:
        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(customers))

        churn_count = (
            customers["predicted_churn"].astype(str) == "Yes"
        ).sum()

        col2.metric("Predicted Churn", int(churn_count))
        col3.metric(
            "Predicted Retained",
            int(len(customers) - churn_count)
        )

        st.divider()

        search_id = st.text_input(
            "Search Customer by Customer ID"
        )

        if search_id:
            customers = customers[
                customers["customerID"].astype(str).str.contains(
                    search_id,
                    case=False,
                    na=False
                )
            ]

        st.subheader("Stored Customer Information")

        st.dataframe(
            customers,
            use_container_width=True,
            hide_index=True
        )

        csv_data = customers.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Customer Records CSV",
            data=csv_data,
            file_name="customer_churn_records.csv",
            mime="text/csv"
        )


# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About Customer Churn Prediction")

    st.markdown("""
    ### Project Overview

    Customer Churn Prediction is a Machine Learning project
    that predicts whether a customer is likely to leave a service.

    ### Machine Learning Algorithms
    - Logistic Regression
    - Random Forest Classifier

    ### Evaluation Techniques
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC
    - Confusion Matrix
    - Classification Report

    ### Explainable AI
    - Feature Importance
    - SHAP Explainability

    ### Database
    - SQLite
    - Customer record storage
    - Prediction history

    ### Technology Stack
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib
    - Seaborn
    - SHAP
    - SQLite
    """)
