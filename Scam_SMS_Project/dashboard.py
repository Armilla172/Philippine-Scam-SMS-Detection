"""Philippine Scam SMS Detection System — Streamlit Dashboard."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

from auth import authenticate_user, init_auth_db, register_user

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Philippine Scam SMS Detection",
    page_icon=":material/shield:",
    layout="wide",
)

# ==========================================
# FILE LOCATIONS & PALETTE
# ==========================================

DATA_FILE = Path("data/processed/combined_sms_dataset.csv")
LR_FILE = Path("models/logistic_regression.pkl")
NB_FILE = Path("models/naive_bayes.pkl")
RF_FILE = Path("models/random_forest.pkl")
RESULT_FILE = Path("models/model_comparison.csv")
HISTORY_FILE = Path("data/processed/detection_history.csv")

BLUE_PRIMARY = "#1D4ED8"
BLUE_SECONDARY = "#38BDF8"
BLUE_TERTIARY = "#4F46E5"
SPAM_RED = "#DC2626"
ACTIVE_DETECTION_MODEL = "Logistic Regression"
COMPARED_MODELS = ("Logistic Regression", "Naive Bayes", "Random Forest")

STOP_WORDS = {
    "the", "and", "for", "you", "your", "are", "this", "that", "with", "have",
    "from", "will", "our", "was", "but", "not", "can", "all", "has", "had",
    "been", "please", "thank", "thanks", "ang", "ng", "sa", "na", "at", "ako",
    "mo", "ko", "po", "mga", "para", "ito", "siya", "kami", "kita", "may", "ba",
}

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

init_auth_db()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None


# ==========================================
# DATA & MODEL LOADERS
# ==========================================


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load and normalize the labeled SMS dataset."""
    dataset = pd.read_csv(DATA_FILE)
    dataset = dataset.dropna(subset=["text", "label"]).copy()
    dataset["text"] = dataset["text"].astype(str)
    dataset["label"] = dataset["label"].astype(int)
    return dataset


@st.cache_resource
def load_models() -> dict[str, object]:
    """Load pre-trained classification pipelines."""
    return {
        "Logistic Regression": joblib.load(LR_FILE),
        "Naive Bayes": joblib.load(NB_FILE),
        "Random Forest": joblib.load(RF_FILE),
    }


@st.cache_data
def load_model_results() -> pd.DataFrame:
    """Load saved evaluation metrics for model comparison."""
    return pd.read_csv(RESULT_FILE)


@st.cache_data
def compute_spam_word_counts(dataset: pd.DataFrame) -> tuple[list[tuple[str, int]], list[str]]:
    """Extract filtered spam keywords and top frequencies."""
    spam_text = " ".join(dataset.loc[dataset["label"] == 1, "text"].astype(str)).lower()
    words = re.findall(r"[a-zA-Z]{3,}", spam_text)
    filtered_words = [word for word in words if word not in STOP_WORDS]
    common_words = Counter(filtered_words).most_common(15)
    return common_words, filtered_words


@st.cache_data
def compute_confusion_matrices(_models: dict[str, object], dataset: pd.DataFrame) -> dict[str, list[list[int]]]:
    """Compute confusion matrices on the deterministic 80/20 stratified split."""
    _, x_test, _, y_test = train_test_split(
        dataset["text"],
        dataset["label"],
        test_size=0.20,
        random_state=42,
        stratify=dataset["label"],
    )
    matrices: dict[str, list[list[int]]] = {}
    for model_name in COMPARED_MODELS:
        preds = _models[model_name].predict(x_test)
        matrices[model_name] = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()
    return matrices


# ==========================================
# USER LOGIN / SIGN UP GATE
# ==========================================


def render_auth_gate() -> None:
    """Display the blue-themed user login and registration gate."""
    _, center_col, _ = st.columns([1, 1.35, 1])

    with center_col:
        st.title(":material/shield: Philippine Scam SMS Detection")
        st.caption("Sign in to analyze SMS messages, explore analytics, and compare ML models.")

        with st.container(border=True):
            auth_mode = st.segmented_control(
                "Account action",
                options=["Log in", "Sign up"],
                default="Log in",
                selection_mode="single",
                label_visibility="collapsed",
                width="stretch",
                key="auth_mode",
            )

            if auth_mode == "Sign up":
                with st.form("signup_form", clear_on_submit=False):
                    full_name = st.text_input(
                        "Full name",
                        placeholder="Juan Dela Cruz",
                        key="signup_full_name",
                    )
                    username = st.text_input(
                        "Username",
                        placeholder="juan.delacruz",
                        key="signup_username",
                    )
                    email = st.text_input(
                        "Email (optional)",
                        placeholder="juan@example.com",
                        key="signup_email",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="At least 6 characters",
                        key="signup_password",
                    )
                    confirm_password = st.text_input(
                        "Confirm password",
                        type="password",
                        placeholder="Re-enter your password",
                        key="signup_confirm_password",
                    )
                    submitted = st.form_submit_button(
                        "Create account",
                        type="primary",
                        icon=":material/person_add:",
                        width="stretch",
                        key="signup_submit",
                    )

                if submitted:
                    ok, feedback = register_user(
                        username=username,
                        full_name=full_name,
                        password=password,
                        confirm_password=confirm_password,
                        email=email,
                    )
                    if ok:
                        st.success(feedback, title="Account created")
                    else:
                        st.error(feedback, title="Sign up failed")
            else:
                with st.form("login_form", clear_on_submit=False):
                    username = st.text_input(
                        "Username",
                        placeholder="Enter your username",
                        key="login_username",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                        key="login_password",
                    )
                    submitted = st.form_submit_button(
                        "Log in",
                        type="primary",
                        icon=":material/login:",
                        width="stretch",
                        key="login_submit",
                    )

                if submitted:
                    user = authenticate_user(username=username, password=password)
                    if user is not None:
                        st.session_state.logged_in = True
                        st.session_state.current_user = user
                        st.rerun()
                    else:
                        st.error(
                            "Invalid username or password. Please check your credentials and try again.",
                            title="Authentication failed",
                        )

                st.info(
                    "Starter demo credentials — Username: `demo` | Password: `demo123`",
                    icon=":material/info:",
                )


if not st.session_state.logged_in:
    render_auth_gate()
    st.stop()


# ==========================================
# AUTHENTICATED DATA LOAD & SIDEBAR
# ==========================================

df = load_dataset()
models = load_models()
results = load_model_results()

total_messages = len(df)
spam_count = int((df["label"] == 1).sum())
legit_count = int((df["label"] == 0).sum())

current_user = st.session_state.current_user or {}

with st.sidebar:
    st.subheader(":material/account_circle: Signed-in user")
    with st.container(border=True):
        st.markdown(f"**{current_user.get('full_name', 'User')}**")
        st.caption(f"@{current_user.get('username', 'unknown')}")
        if current_user.get("email"):
            st.caption(current_user["email"])
        st.badge("Authenticated", icon=":material/verified_user:", color="blue")

    if st.button(
        "Log out",
        icon=":material/logout:",
        width="stretch",
        key="logout_btn",
    ):
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.rerun()

    st.space("small")
    st.subheader(":material/database: Dataset summary")
    st.caption(f"Total messages: **{total_messages:,}**")
    st.caption(f"Spam: **{spam_count:,}** | Legitimate: **{legit_count:,}**")


# ==========================================
# HEADER
# ==========================================

st.title(":material/shield: Philippine Scam SMS Detection System")
st.markdown("### Machine learning-based SMS classification")
st.caption(
    "Detect suspicious SMS messages using Logistic Regression (selected from model comparison with Naive Bayes and Random Forest)."
)

# ==========================================
# OVERVIEW METRICS
# ==========================================

st.subheader("System overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total dataset", f"{total_messages:,}", border=True)
col2.metric("Spam messages", f"{spam_count:,}", border=True)
col3.metric("Legitimate messages", f"{legit_count:,}", border=True)
col4.metric("Active model", ACTIVE_DETECTION_MODEL, border=True)

st.space("small")

# ==========================================
# FOUR MAIN TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/search: SMS detection",
        ":material/analytics: Analytics dashboard",
        ":material/model_training: Model comparison",
        ":material/database: Dataset",
    ],
    on_change="rerun",
    key="main_tabs",
)


# ==========================================
# TAB 1: SMS DETECTION
# ==========================================

with tab1:
    st.header("SMS message detection")
    st.write(
        "Enter or paste a Philippine SMS message to check whether it is Spam or Legitimate."
    )

    with st.container(border=True):
        message = st.text_area(
            "Enter your SMS message:",
            height=160,
            placeholder="Type or paste your SMS message here...",
            key="sms_input",
        )

        st.caption(f"Detection model: **{ACTIVE_DETECTION_MODEL}**")

        analyze_clicked = st.button(
            "Analyze SMS message",
            type="primary",
            icon=":material/search:",
            width="stretch",
            key="analyze_sms_btn",
        )

    if analyze_clicked:
        if not message.strip():
            st.warning("Please enter an SMS message first.", title="Empty message")
        else:
            selected_model = ACTIVE_DETECTION_MODEL
            model = models[selected_model]
            prediction = int(model.predict([message])[0])
            probabilities = model.predict_proba([message])[0]
            classes = list(model.classes_)
            confidence = float(probabilities[classes.index(prediction)]) * 100
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if prediction == 1:
                st.error(
                    "Be careful. Do not click suspicious links or share personal information.",
                    title="Scam / spam message detected",
                    icon=":material/warning:",
                )
            else:
                st.info(
                    "The model classified this message as legitimate. Still verify unfamiliar senders.",
                    title="Legitimate message predicted",
                    icon=":material/check_circle:",
                )

            res_col1, res_col2, res_col3 = st.columns(3)
            res_col1.metric("Model confidence score", f"{confidence:.2f}%", border=True)
            res_col2.metric("Model used", selected_model, border=True)
            res_col3.metric("Checked at", timestamp, border=True)

            HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            new_record = pd.DataFrame(
                [
                    {
                        "timestamp": timestamp,
                        "text": message.strip(),
                        "predicted_label": prediction,
                        "confidence": round(confidence, 2),
                        "model": selected_model,
                        "verified_label": "",
                    }
                ]
            )
            new_record.to_csv(
                HISTORY_FILE,
                mode="a",
                header=not HISTORY_FILE.exists(),
                index=False,
                encoding="utf-8-sig",
            )
            st.caption(
                "Prediction saved to detection history. "
                "It is not automatically treated as a verified label."
            )


# ==========================================
# TAB 2: ANALYTICS DASHBOARD
# ==========================================

with tab2:
    if tab2.open:
        st.header("SMS analytics dashboard")
        st.write(
            "Explore the distribution and text patterns of messages in the combined dataset."
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Spam vs legitimate")
            pie_data = pd.DataFrame(
                {
                    "Category": ["Spam", "Legitimate"],
                    "Count": [spam_count, legit_count],
                }
            )
            fig = px.pie(
                pie_data,
                names="Category",
                values="Count",
                hole=0.55,
                color="Category",
                color_discrete_map={
                    "Spam": SPAM_RED,
                    "Legitimate": BLUE_PRIMARY,
                },
            )
            fig.update_layout(margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Donut chart comparing spam and legitimate SMS message counts",
            )

        with col2:
            st.subheader("Message distribution")
            bar_data = pd.DataFrame(
                {
                    "Category": ["Spam", "Legitimate"],
                    "Messages": [spam_count, legit_count],
                }
            )
            fig = px.bar(
                bar_data,
                x="Category",
                y="Messages",
                color="Category",
                text="Messages",
                color_discrete_map={
                    "Spam": SPAM_RED,
                    "Legitimate": BLUE_PRIMARY,
                },
            )
            fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Bar chart showing total spam versus legitimate SMS counts",
            )

        st.subheader("Most common spam words")
        common_words, filtered_words = compute_spam_word_counts(df)

        if common_words:
            word_df = pd.DataFrame(common_words, columns=["Word", "Frequency"])
            fig = px.bar(
                word_df.sort_values("Frequency"),
                x="Frequency",
                y="Word",
                orientation="h",
                color="Frequency",
                color_continuous_scale="Blues",
            )
            fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Horizontal bar chart of the 15 most frequent words in spam SMS messages",
            )

        st.subheader("Spam SMS word cloud")
        if filtered_words:
            wordcloud = WordCloud(
                width=1000,
                height=400,
                background_color="#F8FAFC",
                colormap="Blues",
            ).generate(" ".join(filtered_words))

            fig_wc, ax = plt.subplots(figsize=(12, 5))
            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(
                fig_wc,
                width="stretch",
                alt="Word cloud of common terms found in spam SMS messages",
            )
            plt.close(fig_wc)

        st.subheader("Actual system detection history")
        if HISTORY_FILE.exists():
            history = pd.read_csv(HISTORY_FILE)
            st.metric("Total messages checked", len(history), border=True)
            st.dataframe(
                history[["timestamp", "text", "predicted_label", "confidence", "model"]],
                width="stretch",
                hide_index=True,
                alt="Table of recent SMS predictions and confidence scores",
            )
        else:
            st.info(
                "No messages have been checked yet. Use the SMS detection tab to begin.",
                icon=":material/info:",
            )


# ==========================================
# TAB 3: MODEL COMPARISON
# ==========================================

with tab3:
    if tab3.open:
        st.header("Machine learning model comparison")
        st.write(
            "Compare Logistic Regression, Naive Bayes, and Random Forest using their evaluation metrics. "
            f"**{ACTIVE_DETECTION_MODEL}** is used as the active detection model in the SMS detection tab."
        )

        st.subheader("Performance metrics")
        display_results = results.copy()
        metric_columns = ["Accuracy", "Precision", "Recall", "F1-Score"]

        for column in metric_columns:
            display_results[column] = (display_results[column] * 100).round(2)

        st.dataframe(
            display_results,
            width="stretch",
            hide_index=True,
            alt="Evaluation metrics table comparing Logistic Regression, Naive Bayes, and Random Forest",
        )

        st.subheader("Performance comparison")
        chart_data = results.melt(
            id_vars="Model",
            value_vars=metric_columns,
            var_name="Metric",
            value_name="Score",
        )
        chart_data["Score"] *= 100

        fig = px.bar(
            chart_data,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".2f",
            color_discrete_sequence=[BLUE_PRIMARY, BLUE_SECONDARY, BLUE_TERTIARY],
        )
        fig.update_layout(
            yaxis_title="Performance (%)",
            xaxis_title="Evaluation Metric",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Grouped bar chart comparing accuracy, precision, recall, and F1-score by model",
        )

        st.subheader("Confusion matrices")
        st.caption(
            "Recalculated using the same dataset split and random seed used during model training."
        )

        matrices = compute_confusion_matrices(models, df)
        columns = st.columns(len(COMPARED_MODELS))

        for column, model_name in zip(columns, COMPARED_MODELS):
            with column:
                st.markdown(f"**{model_name}**")
                matrix = matrices[model_name]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=["Predicted Legitimate", "Predicted Spam"],
                        y=["Actual Legitimate", "Actual Spam"],
                        colorscale="Blues",
                        text=matrix,
                        texttemplate="%{text}",
                        showscale=False,
                    )
                )
                fig_cm.update_layout(
                    height=350,
                    margin=dict(t=20, b=20, l=20, r=20),
                )
                st.plotly_chart(
                    fig_cm,
                    width="stretch",
                    alt=f"Confusion matrix heatmap for {model_name}",
                )

        st.warning(
            "These are preliminary results from a random split containing synthetic "
            "legitimate messages. Independent real-world testing is still required.",
            title="Preliminary evaluation notice",
        )


# ==========================================
# TAB 4: DATASET VIEWER
# ==========================================

with tab4:
    if tab4.open:
        st.header("SMS dataset viewer")
        st.write(
            f"Browse, search, and download the {total_messages:,}-message dataset "
            f"({spam_count:,} Spam and {legit_count:,} Legitimate) used to train and evaluate the ML models."
        )

        filter_col1, filter_col2, filter_col3 = st.columns([2, 1.2, 1])
        with filter_col1:
            search_query = st.text_input(
                "Search SMS text",
                placeholder="Filter by keyword or phrase...",
                key="dataset_search",
            )
        with filter_col2:
            label_filter = st.selectbox(
                "Filter by category",
                ["All", "Spam (1)", "Legitimate (0)"],
                key="dataset_label_filter",
            )

        filtered_df = df.copy()
        if label_filter == "Spam (1)":
            filtered_df = filtered_df[filtered_df["label"] == 1]
        elif label_filter == "Legitimate (0)":
            filtered_df = filtered_df[filtered_df["label"] == 0]

        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["text"].str.contains(
                    search_query.strip(), case=False, na=False, regex=False
                )
            ]

        display_df = filtered_df.copy()
        display_df["Category"] = display_df["label"].map({1: "Spam", 0: "Legitimate"})
        display_df.insert(0, "#", range(1, len(display_df) + 1))
        display_df = display_df[["#", "Category", "label", "text"]].rename(
            columns={"label": "Label", "text": "SMS Message"}
        )

        with filter_col3:
            st.space("small")
            st.download_button(
                "Download CSV",
                data=filtered_df[["text", "label"]].to_csv(index=False).encode("utf-8-sig"),
                file_name="combined_sms_dataset.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="download_dataset_csv",
            )

        st.caption(f"Showing **{len(display_df):,}** of **{total_messages:,}** messages")
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            height=480,
            column_config={
                "#": st.column_config.NumberColumn("#", width="small"),
                "Category": st.column_config.TextColumn("Category", width="small"),
                "Label": st.column_config.NumberColumn("Label", width="small"),
                "SMS Message": st.column_config.TextColumn("SMS Message", width="large"),
            },
            alt="Interactive table displaying the SMS dataset messages and labels",
        )


# ==========================================
# FOOTER
# ==========================================

st.space("medium")
st.caption("Philippine Scam SMS Detection System | Machine Learning Academic Project")
st.caption(
    f"Detection model: {ACTIVE_DETECTION_MODEL} | Compared models: Logistic Regression, Naive Bayes, and Random Forest"
)
