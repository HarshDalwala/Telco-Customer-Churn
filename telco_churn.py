import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Telco Customer Churn Prediction")


# ---------------------------------------------------------
# Data Loading
# Keep the CSV file in the same folder as this Python file,
# OR update the path below.
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 3 - grid random search - telco\Telco_Customer_Churn.csv"
)

if not base_folder.exists():
    st.error("Dataset file not found. Please check the CSV path.")
    st.stop()

df = pd.read_csv(base_folder)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
if "customerID" in df.columns:
    df.drop(columns=["customerID"], inplace=True)

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df.drop_duplicates(inplace=True)

for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

for column in df.select_dtypes(exclude=np.number).columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].mode()[0])

if "Churn" not in df.columns:
    st.error("Target column 'Churn' not found in dataset.")
    st.stop()

# Remove rows where target is missing, if any
df = df.dropna(subset=["Churn"]).copy()


# ---------------------------------------------------------
# Column Lists
# ---------------------------------------------------------
target_column = "Churn"
num_col = df.drop(columns=[target_column]).select_dtypes(include=np.number).columns.tolist()
cat_col = df.drop(columns=[target_column]).select_dtypes(exclude=np.number).columns.tolist()


# ---------------------------------------------------------
# Sidebar: Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Summary"

if st.sidebar.button("Show Data Summary", use_container_width=True):
    st.session_state.active_section = "Data Summary"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Show Train-Test Split Summary", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Show Model Training", use_container_width=True):
    st.session_state.active_section = "Model Training"

if st.sidebar.button("Grid Search CV / Random Search CV", use_container_width=True):
    st.session_state.active_section = "Hyperparameter Tuning"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Prediction", use_container_width=True):
    st.session_state.active_section = "Prediction"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_size = st.session_state.get("test_size", 0.2)
random_state = st.session_state.get("random_state", 42)

model_list = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "K-Nearest Neighbors",
    "AdaBoost",
    "Support Vector Machine",
    "Gaussian Naive Bayes",
    "Extra Trees",
    "Hist Gradient Boosting"
]

if "selected_model" not in st.session_state:
    st.session_state.selected_model = model_list[0]

analysis_type = None
col_name = None
col1_name = None

if active_section == "Train-Test Split":
    st.header("Train-Test Split Settings")

    test_size = st.slider(
        "Select Test Size",
        min_value=0.1,
        max_value=0.5,
        value=float(test_size),
        step=0.1,
        key="test_size"
    )

    random_state = st.number_input(
        "Select Random State",
        min_value=0,
        max_value=1000,
        value=int(random_state),
        step=1,
        key="random_state"
    )

elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select a feature for analysis",
        ["Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis"]
    )

    if analysis_type == "Univariate Analysis":
        col_name = st.selectbox(
            "Select the column for Univariate Analysis",
            df.columns
        )

    elif analysis_type in ["Bivariate Analysis", "Multivariate Analysis"]:
        feature_columns = [column for column in df.columns if column != target_column]
        col1_name = st.selectbox(
            "Select the first column for analysis",
            feature_columns
        )

elif active_section == "Model Training":
    st.header("Model Selection")

    model_choice = st.selectbox(
        "Select a model for individual training",
        model_list,
        index=model_list.index(st.session_state.selected_model)
    )
    st.session_state.selected_model = model_choice

elif active_section == "Hyperparameter Tuning":
    st.header("Hyperparameter Tuning Settings")

    tuning_model = st.selectbox(
        "Select a model for Grid Search / Randomized Search",
        model_list
    )

    cv_value = st.slider("Select CV folds", 2, 10, 5)
    search_iterations = st.slider("Random Search iterations", 5, 30, 10)


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
x = df.drop(columns=[target_column])
y = df[target_column].map({"No": 0, "Yes": 1})

if y.isnull().sum() > 0:
    st.error("Churn column should contain only Yes and No values.")
    st.stop()

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=int(random_state),
    stratify=y
)


# ---------------------------------------------------------
# Data Preprocessing: Encoding and Scaling
# ---------------------------------------------------------
scaler = StandardScaler()
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

x_train_processed = x_train.copy()
x_test_processed = x_test.copy()

if num_col:
    x_train_processed[num_col] = scaler.fit_transform(x_train[num_col])
    x_test_processed[num_col] = scaler.transform(x_test[num_col])

if cat_col:
    x_train_processed[cat_col] = encoder.fit_transform(x_train[cat_col].astype(str))
    x_test_processed[cat_col] = encoder.transform(x_test[cat_col].astype(str))

x_train_processed = x_train_processed.astype(float)
x_test_processed = x_test_processed.astype(float)


# ---------------------------------------------------------
# Model Functions
# ---------------------------------------------------------
def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=int(random_state)),
        "Random Forest": RandomForestClassifier(random_state=int(random_state)),
        "Gradient Boosting": GradientBoostingClassifier(random_state=int(random_state)),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "AdaBoost": AdaBoostClassifier(random_state=int(random_state)),
        "Support Vector Machine": SVC(probability=True, random_state=int(random_state)),
        "Gaussian Naive Bayes": GaussianNB(),
        "Extra Trees": ExtraTreesClassifier(random_state=int(random_state)),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=int(random_state))
    }


def get_parameters(model_name):
    parameters = {
        "Logistic Regression": {
            "C": [0.1, 1, 10],
            "solver": ["liblinear", "lbfgs"]
        },
        "Decision Tree": {
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10]
        },
        "Random Forest": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        },
        "Gradient Boosting": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [2, 3]
        },
        "K-Nearest Neighbors": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"]
        },
        "AdaBoost": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.5, 1.0]
        },
        "Support Vector Machine": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"]
        },
        "Gaussian Naive Bayes": {
            "var_smoothing": [1e-9, 1e-8, 1e-7]
        },
        "Extra Trees": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20]
        },
        "Hist Gradient Boosting": {
            "learning_rate": [0.05, 0.1],
            "max_iter": [100, 200],
            "max_leaf_nodes": [15, 31]
        }
    }
    return parameters[model_name]


def evaluate_model(model, x_test_data, y_test_data):
    prediction = model.predict(x_test_data)

    return {
        "Accuracy": accuracy_score(y_test_data, prediction),
        "Precision": precision_score(y_test_data, prediction, zero_division=0),
        "Recall": recall_score(y_test_data, prediction, zero_division=0),
        "F1 Score": f1_score(y_test_data, prediction, zero_division=0)
    }


def download_model(model, file_name, label):
    model_package = {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "numeric_columns": num_col,
        "categorical_columns": cat_col,
        "feature_columns": x.columns.tolist(),
        "target_column": target_column
    }

    model_bytes = pickle.dumps(model_package)

    st.download_button(
        label=label,
        data=model_bytes,
        file_name=file_name,
        mime="application/octet-stream"
    )


# ---------------------------------------------------------
# Data Summary
# ---------------------------------------------------------
if active_section == "Data Summary":
    st.header("Data Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Duplicate Rows", df.duplicated().sum())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Target Distribution")
    st.write(df[target_column].value_counts())
    target_chart = px.pie(
        df,
        names=target_column,
        title="Churn Distribution"
    )
    st.plotly_chart(target_chart, use_container_width=True)


# ---------------------------------------------------------
# EDA
# ---------------------------------------------------------
elif active_section == "EDA":
    col1, col2 = st.columns(2)

    if analysis_type == "Univariate Analysis":
        if col_name in num_col:
            chart1 = px.histogram(df, x=col_name, title=f"Distribution of {col_name}")
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(df, y=col_name, title=f"Box Plot of {col_name}")
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            chart1 = px.histogram(df, x=col_name, title=f"Count of {col_name}")
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.pie(df, names=col_name, title=f"Distribution of {col_name}")
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Bivariate Analysis":
        if col1_name in num_col:
            chart1 = px.histogram(
                df, x=col1_name, color=target_column,
                title=f"{col1_name} by Churn"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df, x=target_column, y=col1_name,
                title=f"{col1_name} vs Churn"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            count_df = df.groupby([col1_name, target_column]).size().reset_index(name="Count")
            chart1 = px.bar(
                count_df, x=col1_name, y="Count", color=target_column,
                barmode="group", title=f"{col1_name} by Churn"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.sunburst(
                count_df, path=[col1_name, target_column], values="Count",
                title=f"{col1_name} and Churn"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Multivariate Analysis":
        if col1_name in num_col:
            chart1 = px.scatter(
                df, x=col1_name, y="MonthlyCharges", color=target_column,
                title=f"{col1_name} vs Monthly Charges by Churn"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.scatter(
                df, x=col1_name, y="TotalCharges", color=target_column,
                title=f"{col1_name} vs Total Charges by Churn"
            )
            col2.plotly_chart(chart2, use_container_width=True)
        else:
            chart1 = px.histogram(
                df, x=col1_name, color=target_column,
                barmode="group", title=f"{col1_name} and Churn"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.sunburst(
                df, path=[col1_name, "Contract", target_column],
                title=f"{col1_name}, Contract and Churn"
            )
            col2.plotly_chart(chart2, use_container_width=True)


# ---------------------------------------------------------
# Train-Test Split Summary
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.subheader("Train-Test Split Summary")

    st.write(f"X Train Shape: {x_train.shape}")
    st.write(f"X Test Shape: {x_test.shape}")
    st.write(f"Y Train Shape: {y_train.shape}")
    st.write(f"Y Test Shape: {y_test.shape}")

    st.subheader("Encoding and Scaling")
    st.write("Categorical Columns:", cat_col)
    st.write("Numerical Columns:", num_col)
    st.success("Encoding and scaling completed. Scaler and encoder were fitted on training data only.")


# ---------------------------------------------------------
# Model Training: 10 Models
# ---------------------------------------------------------
elif active_section == "Model Training":
    st.header("Train Classification Models")

    if st.button("Train All 10 Models"):
        all_models = get_models()
        trained_models = {}
        result_list = []

        progress = st.progress(0)

        for index, (name, model) in enumerate(all_models.items()):
            model.fit(x_train_processed, y_train)
            trained_models[name] = model

            scores = evaluate_model(model, x_test_processed, y_test)
            scores["Model"] = name
            result_list.append(scores)

            progress.progress((index + 1) / len(all_models))

        st.session_state.trained_models = trained_models
        st.session_state.model_results = pd.DataFrame(result_list)
        st.session_state.best_model_name = (
            st.session_state.model_results.sort_values(
                "F1 Score", ascending=False
            ).iloc[0]["Model"]
        )

        st.success("All 10 models trained successfully!")

    if "model_results" in st.session_state:
        st.subheader("Model Performance Comparison")
        st.dataframe(
            st.session_state.model_results.sort_values("F1 Score", ascending=False),
            use_container_width=True
        )

        st.subheader("Download Specific Model")
        download_choice = st.selectbox(
            "Select model to download",
            list(st.session_state.trained_models.keys())
        )

        download_model(
            st.session_state.trained_models[download_choice],
            download_choice.lower().replace(" ", "_") + ".pkl",
            "Download Selected Model"
        )

        st.subheader("Model Performance Chart")
        chart = px.bar(
            st.session_state.model_results,
            x="Model",
            y="F1 Score",
            title="F1 Score Comparison",
            text_auto=".3f"
        )
        st.plotly_chart(chart, use_container_width=True)
    else:
        st.info("Click 'Train All 10 Models' to train and compare the models.")


# ---------------------------------------------------------
# Grid Search CV and Randomized Search CV
# ---------------------------------------------------------
elif active_section == "Hyperparameter Tuning":
    st.subheader("Grid Search CV and Randomized Search CV")

    selected_model = get_models()[tuning_model]
    parameter_grid = get_parameters(tuning_model)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Run GridSearchCV"):
            with st.spinner("GridSearchCV running..."):
                grid_search = GridSearchCV(
                    selected_model,
                    parameter_grid,
                    cv=cv_value,
                    scoring="f1",
                    n_jobs=-1
                )
                grid_search.fit(x_train_processed, y_train)

            st.session_state.grid_best_model = grid_search.best_estimator_
            st.session_state.grid_best_name = tuning_model + " - GridSearchCV"
            st.write("Best Parameters:", grid_search.best_params_)
            st.write("Best CV F1 Score:", round(grid_search.best_score_, 4))
            grid_scores = evaluate_model(
                grid_search.best_estimator_, x_test_processed, y_test
            )
            st.write("Test Performance:", grid_scores)
            download_model(
                grid_search.best_estimator_,
                "grid_search_best_model.pkl",
                "Download GridSearch Best Model"
            )

    with col2:
        if st.button("Run RandomizedSearchCV"):
            with st.spinner("RandomizedSearchCV running..."):
                random_search = RandomizedSearchCV(
                    selected_model,
                    parameter_grid,
                    n_iter=search_iterations,
                    cv=cv_value,
                    scoring="f1",
                    random_state=int(random_state),
                    n_jobs=-1
                )
                random_search.fit(x_train_processed, y_train)

            st.session_state.random_best_model = random_search.best_estimator_
            st.session_state.random_best_name = tuning_model + " - RandomizedSearchCV"
            st.write("Best Parameters:", random_search.best_params_)
            st.write("Best CV F1 Score:", round(random_search.best_score_, 4))
            random_scores = evaluate_model(
                random_search.best_estimator_, x_test_processed, y_test
            )
            st.write("Test Performance:", random_scores)
            download_model(
                random_search.best_estimator_,
                "random_search_best_model.pkl",
                "Download RandomizedSearch Best Model"
            )


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Model Selection")

    best_candidates = {}

    if "trained_models" in st.session_state:
        for name, trained_model in st.session_state.trained_models.items():
            best_candidates[name] = trained_model

    if "grid_best_model" in st.session_state:
        best_candidates[st.session_state.grid_best_name] = st.session_state.grid_best_model

    if "random_best_model" in st.session_state:
        best_candidates[st.session_state.random_best_name] = st.session_state.random_best_model

    if best_candidates:
        best_results = []

        for name, candidate_model in best_candidates.items():
            scores = evaluate_model(candidate_model, x_test_processed, y_test)
            scores["Model"] = name
            best_results.append(scores)

        best_results_df = pd.DataFrame(best_results)
        best_results_df = best_results_df.sort_values("F1 Score", ascending=False)

        st.subheader("All Model Results")
        st.dataframe(best_results_df, use_container_width=True)

        best_model_name = best_results_df.iloc[0]["Model"]
        best_model = best_candidates[best_model_name]

        st.success(f"Best Model: {best_model_name}")
        st.metric("Best F1 Score", f"{best_results_df.iloc[0]['F1 Score']:.4f}")
        st.metric("Best Accuracy", f"{best_results_df.iloc[0]['Accuracy']:.4f}")

        st.session_state.final_best_model = best_model
        st.session_state.final_best_model_name = best_model_name

        download_model(
            best_model,
            "telco_best_model.pkl",
            "Download Best Model"
        )

        y_pred = best_model.predict(x_test_processed)

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=["Actual No", "Actual Yes"],
            columns=["Predicted No", "Predicted Yes"]
        )
        st.dataframe(cm_df)

        st.subheader("Classification Report")
        st.text(classification_report(
            y_test, y_pred,
            target_names=["No Churn", "Churn"],
            zero_division=0
        ))
    else:
        st.info("First train the 10 models or run GridSearchCV / RandomizedSearchCV.")


# ---------------------------------------------------------
# Prediction App
# ---------------------------------------------------------
elif active_section == "Prediction":
    st.header("Telco Customer Churn Prediction")
    st.write("Enter Customer Details to Predict Churn")

    prediction_model = None
    prediction_model_name = None

    if "final_best_model" in st.session_state:
        prediction_model = st.session_state.final_best_model
        prediction_model_name = st.session_state.final_best_model_name
    elif "trained_models" in st.session_state:
        prediction_model = st.session_state.trained_models.get(
            st.session_state.get("best_model_name")
        )
        prediction_model_name = st.session_state.get("best_model_name")

    if prediction_model is None:
        st.warning("Please train the models first from the Model Training section.")
    else:
        st.info(f"Prediction Model: {prediction_model_name}")

        with st.form("telco_prediction_form"):
            input_values = {}

            col1, col2, col3 = st.columns(3)

            with col1:
                input_values["gender"] = st.selectbox("Gender", df["gender"].unique())
                input_values["SeniorCitizen"] = st.selectbox("Senior Citizen", [0, 1])
                input_values["Partner"] = st.selectbox("Partner", df["Partner"].unique())
                input_values["Dependents"] = st.selectbox("Dependents", df["Dependents"].unique())
                input_values["tenure"] = st.number_input(
                    "Tenure (Months)", min_value=0, max_value=100, value=12
                )
                input_values["PhoneService"] = st.selectbox(
                    "Phone Service", df["PhoneService"].unique()
                )
                input_values["MultipleLines"] = st.selectbox(
                    "Multiple Lines", df["MultipleLines"].unique()
                )

            with col2:
                input_values["InternetService"] = st.selectbox(
                    "Internet Service", df["InternetService"].unique()
                )
                input_values["OnlineSecurity"] = st.selectbox(
                    "Online Security", df["OnlineSecurity"].unique()
                )
                input_values["OnlineBackup"] = st.selectbox(
                    "Online Backup", df["OnlineBackup"].unique()
                )
                input_values["DeviceProtection"] = st.selectbox(
                    "Device Protection", df["DeviceProtection"].unique()
                )
                input_values["TechSupport"] = st.selectbox(
                    "Tech Support", df["TechSupport"].unique()
                )
                input_values["StreamingTV"] = st.selectbox(
                    "Streaming TV", df["StreamingTV"].unique()
                )
                input_values["StreamingMovies"] = st.selectbox(
                    "Streaming Movies", df["StreamingMovies"].unique()
                )

            with col3:
                input_values["Contract"] = st.selectbox(
                    "Contract", df["Contract"].unique()
                )
                input_values["PaperlessBilling"] = st.selectbox(
                    "Paperless Billing", df["PaperlessBilling"].unique()
                )
                input_values["PaymentMethod"] = st.selectbox(
                    "Payment Method", df["PaymentMethod"].unique()
                )
                input_values["MonthlyCharges"] = st.number_input(
                    "Monthly Charges", min_value=0.0, value=70.0
                )
                input_values["TotalCharges"] = st.number_input(
                    "Total Charges", min_value=0.0, value=800.0
                )

            predict_button = st.form_submit_button("Predict Customer Churn")

        if predict_button:
            input_df = pd.DataFrame([input_values])
            input_df = input_df[x.columns]

            if num_col:
                input_df[num_col] = scaler.transform(input_df[num_col])

            if cat_col:
                input_df[cat_col] = encoder.transform(input_df[cat_col].astype(str))

            input_df = input_df.astype(float)
            prediction = prediction_model.predict(input_df)[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("Customer is likely to Churn.")
            else:
                st.success("Customer is likely to Stay.")

            if hasattr(prediction_model, "predict_proba"):
                probability = prediction_model.predict_proba(input_df)[0][1]
                st.metric("Churn Probability", f"{probability * 100:.2f}%")
