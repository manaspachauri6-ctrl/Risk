
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Order Return Risk Prediction",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 E-Commerce Order Return-Risk Prediction System")
st.markdown(
    "### Machine Learning Prediction using Naive Bayes Theorem"
)

st.write(
    "This system predicts whether an e-commerce order "
    "has a high or low return risk."
)

sns.set_theme(style="whitegrid")


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():

    np.random.seed(42)

    n = 1500

    order_value = np.random.randint(300, 15000, n)
    quantity = np.random.randint(1, 6, n)
    discount = np.random.randint(0, 61, n)
    delivery_days = np.random.randint(1, 16, n)
    previous_returns = np.random.randint(0, 7, n)

    category = np.random.choice(
        ["Electronics", "Fashion", "Home", "Beauty", "Sports"],
        n
    )

    payment = np.random.choice(
        ["COD", "UPI", "Card", "Net Banking"],
        n
    )

    # Generate demo return labels using a probability pattern

    score = (
        -2.2
        + (discount * 0.035)
        + (delivery_days * 0.11)
        + (previous_returns * 0.48)
        + (quantity * 0.12)
        + (order_value / 15000 * 0.45)
        + np.where(payment == "COD", 0.55, 0)
        + np.where(category == "Fashion", 0.45, 0)
    )

    probability = 1 / (1 + np.exp(-score))

    returned = np.random.binomial(1, probability)

    df = pd.DataFrame({
        "Order_Value": order_value,
        "Quantity": quantity,
        "Discount": discount,
        "Delivery_Days": delivery_days,
        "Previous_Returns": previous_returns,
        "Category": category,
        "Payment_Method": payment,
        "Returned": returned
    })

    return df


# ---------------- DATA SELECTION ----------------

st.sidebar.header("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset (optional)",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        required_columns = [
            "Order_Value", "Quantity", "Discount",
            "Delivery_Days", "Previous_Returns",
            "Category", "Payment_Method", "Returned"
        ]

        if not all(col in data.columns for col in required_columns):
            st.error(
                "CSV must contain these columns: "
                + ", ".join(required_columns)
            )
            st.stop()

        data = data[required_columns].copy()

    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

else:
    data = load_data()


# ---------------- DATA PREPROCESSING ----------------

data = data.drop_duplicates()

numeric_features = [
    "Order_Value",
    "Quantity",
    "Discount",
    "Delivery_Days",
    "Previous_Returns"
]

categorical_features = [
    "Category",
    "Payment_Method"
]

target = "Returned"

data[target] = pd.to_numeric(data[target], errors="coerce")
data = data.dropna(subset=[target])
data = data[data[target].isin([0, 1])]
data[target] = data[target].astype(int)

for col in numeric_features:
    data[col] = pd.to_numeric(data[col], errors="coerce")

if len(data) < 20 or data[target].nunique() < 2:
    st.error("Dataset needs at least 20 valid rows and both target classes.")
    st.stop()

X = data[numeric_features + categorical_features]
y = data[target]


# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ---------------- PREPROCESSING PIPELINE ----------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# ---------------- NAIVE BAYES MODEL ----------------

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", GaussianNB())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# ---------------- MODEL EVALUATION ----------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)


# ---------------- DASHBOARD METRICS ----------------

st.divider()
st.header("📊 Project Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Orders", f"{len(data):,}")
c2.metric("Return Rate", f"{data[target].mean()*100:.2f}%")
c3.metric("Model Accuracy", f"{accuracy*100:.2f}%")
c4.metric("High Return Orders", int(data[target].sum()))

st.divider()

st.subheader("🎯 Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", f"{accuracy*100:.2f}%")
m2.metric("Precision", f"{precision*100:.2f}%")
m3.metric("Recall", f"{recall*100:.2f}%")
m4.metric("F1 Score", f"{f1*100:.2f}%")


# ---------------- DATA PREVIEW ----------------

st.header("📋 Dataset Preview")

st.dataframe(data.head(15), use_container_width=True)

st.write("Dataset Shape:", data.shape)

st.write("Missing Values:")
st.dataframe(
    data.isnull().sum().rename("Missing Values")
)


# ---------------- HISTPLOT ----------------

st.divider()
st.header("📈 Histplot - Order Value Distribution")

fig1, ax1 = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=data,
    x="Order_Value",
    hue="Returned",
    bins=30,
    kde=True,
    element="step",
    ax=ax1
)

ax1.set_title("Order Value Distribution by Return Status")
ax1.set_xlabel("Order Value (₹)")
ax1.set_ylabel("Number of Orders")

st.pyplot(fig1)
plt.close(fig1)


# ---------------- SCATTER PLOT ----------------

st.header("🔵 Scatter Plot - Order Value vs Delivery Days")

fig2, ax2 = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=data,
    x="Order_Value",
    y="Delivery_Days",
    hue="Returned",
    palette="Set1",
    alpha=0.7,
    ax=ax2
)

ax2.set_title("Order Value vs Delivery Days")
ax2.set_xlabel("Order Value (₹)")
ax2.set_ylabel("Delivery Days")

st.pyplot(fig2)
plt.close(fig2)


# ---------------- CONFUSION MATRIX ----------------

st.divider()
st.header("❌ Error Analysis - Confusion Matrix")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

fig3, ax3 = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Returned", "Returned"],
    yticklabels=["Not Returned", "Returned"],
    ax=ax3
)

ax3.set_xlabel("Predicted Values")
ax3.set_ylabel("Actual Values")
ax3.set_title("Naive Bayes Confusion Matrix")

st.pyplot(fig3)
plt.close(fig3)


# ---------------- PREDICTION ERROR GRAPH ----------------

st.header("📉 Prediction Error Analysis")

errors = (y_test.to_numpy() != y_pred).astype(int)

error_data = pd.DataFrame({
    "Prediction Result": ["Correct", "Incorrect"],
    "Number of Orders": [
        int((errors == 0).sum()),
        int((errors == 1).sum())
    ]
})

fig4, ax4 = plt.subplots(figsize=(8, 4))

sns.barplot(
    data=error_data,
    x="Prediction Result",
    y="Number of Orders",
    hue="Prediction Result",
    palette="Set2",
    legend=False,
    ax=ax4
)

ax4.set_title("Correct vs Incorrect Predictions")

st.pyplot(fig4)
plt.close(fig4)

st.write("Total Incorrect Predictions:", int(errors.sum()))


# ---------------- CLASSIFICATION REPORT ----------------

st.header("📑 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Not Returned", "Returned"],
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).transpose(),
    use_container_width=True
)


# ---------------- USER PREDICTION SYSTEM ----------------

st.divider()

st.header("🔮 Predict New Order Return Risk")

st.write("Enter the order details below.")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        order_value_input = st.number_input(
            "Order Value (₹)",
            min_value=1,
            max_value=1000000,
            value=2500
        )

        quantity_input = st.number_input(
            "Quantity",
            min_value=1,
            max_value=100,
            value=2
        )

        discount_input = st.slider(
            "Discount (%)",
            min_value=0,
            max_value=100,
            value=20
        )

        delivery_input = st.number_input(
            "Delivery Days",
            min_value=1,
            max_value=100,
            value=5
        )

    with col2:
        previous_input = st.number_input(
            "Previous Returns",
            min_value=0,
            max_value=100,
            value=1
        )

        category_input = st.selectbox(
            "Product Category",
            ["Electronics", "Fashion", "Home", "Beauty", "Sports"]
        )

        payment_input = st.selectbox(
            "Payment Method",
            ["COD", "UPI", "Card", "Net Banking"]
        )

    submitted = st.form_submit_button(
        "🚀 Predict Return Risk",
        use_container_width=True
    )


if submitted:

    new_order = pd.DataFrame([{
        "Order_Value": order_value_input,
        "Quantity": quantity_input,
        "Discount": discount_input,
        "Delivery_Days": delivery_input,
        "Previous_Returns": previous_input,
        "Category": category_input,
        "Payment_Method": payment_input
    }])

    prediction = model.predict(new_order)[0]

    risk_probability = model.predict_proba(new_order)[0][1]

    st.subheader("📌 Prediction Result")

    st.metric(
        "Return Probability",
        f"{risk_probability*100:.2f}%"
    )

    st.progress(float(risk_probability))

    if prediction == 1:

        st.error("⚠️ HIGH RETURN RISK")
        st.write(
            "The model predicts that this order may be returned."
        )

    else:

        st.success("✅ LOW RETURN RISK")
        st.write(
            "The model predicts that this order is less likely to be returned."
        )

    st.write("Prediction Class:", int(prediction))

    st.caption(
        "This is a machine-learning estimate, not a guarantee."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    ### 🛒 Order Return-Risk Prediction System

    **Algorithm:** Gaussian Naive Bayes

    **Libraries:** Python, Pandas, NumPy, Scikit-learn,
    Matplotlib, Seaborn and Streamlit

    **Project Type:** Machine Learning - Classification
    """
)
