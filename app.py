
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ================= PAGE CONFIGURATION =================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ================= CUSTOM DESIGN =================

st.markdown("""
<style>

/* Main background and default text */
.stApp {
    background-color: #F1F5F9;
    color: #111827;
}

html, body, [class*="css"] {
    color: #111827 !important;
}

/* Main headings */
h1 {
    color: #142B4A !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #1E3A5F !important;
    font-weight: 700 !important;
}

/* Paragraphs and labels */
p, label, span, li,
.stMarkdown, .stText {
    color: #111827;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #142B4A;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: #203D61;
    border-radius: 8px;
    padding: 8px;
    margin-bottom: 6px;
}

/* Input boxes */
.stNumberInput input,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border-radius: 8px !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #D8E1EC;
    border-left: 5px solid #D6A441;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(20,43,74,0.06);
}

div[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"] {
    color: #142B4A !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton > button {
    background-color: #142B4A;
    color: #FFFFFF !important;
    border: 2px solid #142B4A;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 22px;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #D6A441;
    border-color: #D6A441;
    color: #142B4A !important;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid #CBD5E1;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #CBD5E1 !important;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ================= LOAD DATASET =================

@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")


try:
    df = load_data()

except FileNotFoundError:
    st.error("student_data.csv not found! Check your project folder.")
    st.stop()


required_columns = [
    "study_hours",
    "previous_score",
    "final_score"
]

if not all(col in df.columns for col in required_columns):
    st.error("Dataset columns do not match.")
    st.write("Available columns:", list(df.columns))
    st.stop()


df = df[required_columns].apply(
    pd.to_numeric, errors="coerce"
).dropna()


if len(df) < 5:
    st.error("At least 5 valid student records are required.")
    st.stop()


# ================= MACHINE LEARNING MODEL =================

X = df[["study_hours", "previous_score"]]
y = df["final_score"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)


# ================= SIDEBAR =================

st.sidebar.title("🎓 STUDENT ANALYTICS")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Predict Performance",
        "Data Analysis",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Project | Python")


# ================= DASHBOARD =================

if page == "Dashboard":

    st.title("Student Performance Dashboard")

    st.markdown(
        "Monitor academic data and explore student performance "
        "using Machine Learning."
    )

    st.divider()

    # Dashboard metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Students",
        len(df)
    )

    col2.metric(
        "Average Final Score",
        f"{df['final_score'].mean():.2f}"
    )

    col3.metric(
        "Model MAE",
        f"{mae:.2f}"
    )

    st.divider()

    # Performance chart

    st.subheader("Academic Performance Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        df["final_score"],
        bins=10,
        color="#D6A441",
        edgecolor="#142B4A",
        alpha=0.9
    )

    ax.set_xlabel("Final Score", color="#142B4A")
    ax.set_ylabel("Number of Students", color="#142B4A")
    ax.set_title("Distribution of Final Scores", color="#142B4A")

    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#F1F5F9")

    ax.tick_params(colors="#142B4A")

    st.pyplot(fig)

    st.subheader("Student Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )


# ================= PREDICTION =================

elif page == "Predict Performance":

    st.title("Predict Student Performance")

    st.markdown(
        "Enter academic details below to estimate "
        "the student's final examination score."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        hours = st.number_input(
            "📚 Study Hours",
            min_value=float(df["study_hours"].min()),
            max_value=float(df["study_hours"].max()),
            value=float(df["study_hours"].median()),
            step=0.5
        )

    with col2:

        previous = st.number_input(
            "📝 Previous Score",
            min_value=float(df["previous_score"].min()),
            max_value=float(df["previous_score"].max()),
            value=float(df["previous_score"].median()),
            step=1.0
        )

    st.markdown("---")

    if st.button("Predict Final Score", type="primary"):

        input_data = pd.DataFrame([{
            "study_hours": hours,
            "previous_score": previous
        }])

        result = model.predict(input_data)[0]

        result = max(
            float(df["final_score"].min()),
            min(float(df["final_score"].max()), result)
        )

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Final Score",
            f"{result:.2f}"
        )

        st.success("Prediction generated successfully!")

        # Score visualization

        score_min = float(df["final_score"].min())
        score_max = float(df["final_score"].max())

        if score_max > score_min:
            progress = (result - score_min) / (score_max - score_min)
        else:
            progress = 0

        st.progress(progress)

        st.caption(
            "Prediction is an estimate based on the training dataset. "
            "It is not a guaranteed examination result."
        )


# ================= DATA ANALYSIS =================

elif page == "Data Analysis":

    st.title("Student Data Analysis")

    st.markdown(
        "Explore how study hours and previous scores "
        "relate to final examination performance."
    )

    st.divider()

    # Study hours vs final score

    st.subheader("Study Hours vs Final Score")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.scatter(
        df["study_hours"],
        df["final_score"],
        color="#2563EB",
        edgecolors="#142B4A",
        s=65
    )

    ax.set_xlabel("Study Hours", color="#142B4A")
    ax.set_ylabel("Final Score", color="#142B4A")
    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#F1F5F9")

    ax.tick_params(colors="#142B4A")

    st.pyplot(fig)

    # Previous score vs final score

    st.subheader("Previous Score vs Final Score")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.scatter(
        df["previous_score"],
        df["final_score"],
        color="#D6A441",
        edgecolors="#142B4A",
        s=65
    )

    ax.set_xlabel("Previous Score", color="#142B4A")
    ax.set_ylabel("Final Score", color="#142B4A")
    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#F1F5F9")

    ax.tick_params(colors="#142B4A")

    st.pyplot(fig)

    # Evaluation

    st.divider()

    st.subheader("Model Evaluation")

    col1, col2 = st.columns(2)

    col1.metric(
        "Mean Absolute Error",
        f"{mae:.2f}"
    )

    col2.metric(
        "R² Score",
        f"{r2:.3f}"
    )

    st.caption(
        "R² measures how well the model explains variation "
        "in test-set scores. Negative values are possible."
    )


# ================= ABOUT PROJECT =================

elif page == "About Project":

    st.title("About Our Project")

    st.markdown("""
    ### Student Performance Prediction System

    This project uses Machine Learning to estimate
    student final examination scores.

    ---

    ### Input Parameters

    - Study Hours
    - Previous Examination Score

    ### Prediction Output

    - Estimated Final Examination Score

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - Matplotlib
    - Streamlit

    ### Machine Learning Algorithm

    Random Forest Regressor

    ### Project Objective

    To understand how study habits and previous
    academic performance relate to final examination scores.

    """)

    st.info(
        "Developed as a Student Performance Prediction "
        "Machine Learning academic project."
    )
