

import json
import pickle
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Customer Sentiment AI",
    page_icon="🛍️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# ================= PROFESSIONAL AI CSS =================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at 10% 5%, rgba(0, 194, 255, 0.16), transparent 35%),
        radial-gradient(ellipse at 90% 20%, rgba(89, 76, 255, 0.14), transparent 35%),
        linear-gradient(135deg, #050b18 0%, #0a1428 50%, #07101f 100%);
    color: #eaf6ff;
}

header[data-testid="stHeader"] {
    background: rgba(5, 11, 24, 0.7);
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 15% 20%, rgba(0, 225, 255, 0.20), transparent 35%),
        radial-gradient(circle at 85% 80%, rgba(80, 75, 255, 0.25), transparent 40%),
        linear-gradient(120deg, #0b1930, #102c50, #101b3d);
    padding: 65px 30px;
    border-radius: 25px;
    text-align: center;
    color: white;
    margin-bottom: 30px;
    border: 1px solid rgba(0, 212, 255, 0.35);
    box-shadow: 0 0 30px rgba(0, 190, 255, 0.12),
                0 15px 50px rgba(0, 0, 0, 0.35);
}

.main-title h1 {
    color: #ffffff !important;
    font-size: 42px;
    font-weight: 850;
    letter-spacing: 1px;
    margin-bottom: 14px;
    text-shadow: 0 0 22px rgba(0, 220, 255, 0.4);
}

.main-title p {
    color: #b9eaff !important;
    font-size: 17px;
    letter-spacing: 0.5px;
}

.section-title {
    color: #63e5ff;
    font-size: 25px;
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 20px;
    text-shadow: 0 0 15px rgba(0, 210, 255, 0.22);
}

.info-card {
    background: linear-gradient(145deg, rgba(20, 43, 72, 0.95), rgba(11, 25, 47, 0.95));
    border: 1px solid rgba(0, 207, 255, 0.30);
    border-radius: 18px;
    padding: 25px;
    min-height: 135px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.22);
    transition: 0.3s ease;
}

.info-card:hover {
    transform: translateY(-5px);
    border-color: #00d9ff;
    box-shadow: 0 0 22px rgba(0, 217, 255, 0.18);
}

.info-card h4 {
    color: #8eabc8;
    font-size: 13px;
    letter-spacing: 1px;
    margin-bottom: 14px;
}

.info-card h2 {
    color: #66e7ff;
    font-size: 30px;
    font-weight: 850;
    margin: 0;
}

.result-card {
    background: linear-gradient(145deg, rgba(17, 42, 72, 0.98), rgba(9, 22, 43, 0.98));
    padding: 40px 25px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid rgba(0, 210, 255, 0.35);
    box-shadow: 0 0 30px rgba(0, 190, 255, 0.10);
    margin-top: 15px;
}

.positive {
    color: #35f0b0;
    font-size: 39px;
    font-weight: 850;
    text-shadow: 0 0 18px rgba(53, 240, 176, 0.25);
}

.negative {
    color: #ff6b85;
    font-size: 39px;
    font-weight: 850;
    text-shadow: 0 0 18px rgba(255, 107, 133, 0.25);
}

.result-subtitle {
    color: #a8bfd8;
    font-size: 15px;
}

.resource-card {
    background: linear-gradient(145deg, rgba(19, 42, 70, 0.96), rgba(10, 23, 43, 0.96));
    border: 1px solid rgba(91, 190, 255, 0.24);
    padding: 23px;
    border-radius: 18px;
    min-height: 145px;
    margin-bottom: 14px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.20);
    transition: 0.3s ease;
}

.resource-card:hover {
    transform: translateY(-4px);
    border-color: #00d9ff;
    box-shadow: 0 0 22px rgba(0, 210, 255, 0.13);
}

.resource-card h4 {
    color: #63e5ff;
    margin-bottom: 12px;
    font-size: 18px;
}

.resource-card p {
    color: #b4c9df;
    font-size: 14px;
    line-height: 1.7;
}

div.stButton > button,
div[data-testid="stDownloadButton"] > button,
div[data-testid="stLinkButton"] > a {
    background: linear-gradient(110deg, #087fae, #05b9d6, #3769ed);
    color: white !important;
    border: 1px solid rgba(100, 235, 255, 0.45);
    border-radius: 12px;
    font-weight: 750;
    padding: 12px 15px;
    min-height: 49px;
    box-shadow: 0 5px 18px rgba(0, 180, 255, 0.18);
    transition: 0.25s ease;
}

div.stButton > button:hover,
div[data-testid="stDownloadButton"] > button:hover,
div[data-testid="stLinkButton"] > a:hover {
    background: linear-gradient(110deg, #075c87, #087fae);
    border-color: #6beaff;
    transform: translateY(-2px);
    box-shadow: 0 0 22px rgba(0, 210, 255, 0.35);
}

.stTextArea textarea {
    background: rgba(13, 30, 53, 0.96) !important;
    color: #ffffff !important;
    border: 1px solid rgba(0, 208, 255, 0.4) !important;
    border-radius: 14px;
}

.stTextArea textarea::placeholder {
    color: #8caac5 !important;
}

div[data-testid="stSelectbox"] {
    background: rgba(14, 31, 54, 0.95);
    border-radius: 12px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stTextArea"] label {
    color: #c7e5fa !important;
}

div[data-testid="stMetric"] {
    background: rgba(17, 40, 68, 0.95);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid rgba(0, 205, 255, 0.25);
}

div[data-testid="stMetric"] label {
    color: #a9c8e4 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #61e5ff !important;
}

.stApp p,
.stApp label,
.stApp li {
    color: #c5d9ed;
}

.stCaption {
    color: #94b4d1 !important;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

div[data-testid="stProgressBar"] > div {
    background: rgba(70, 105, 140, 0.3);
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #00b9df, #5479ff);
}

div[data-testid="stExpander"] {
    background: rgba(13, 29, 51, 0.95);
    border: 1px solid rgba(0, 205, 255, 0.25);
    border-radius: 14px;
}

hr {
    border-color: rgba(0, 205, 255, 0.22);
}

.footer {
    text-align: center;
    color: #8caac5;
    padding: 25px;
    font-size: 13px;
    background: rgba(12, 27, 48, 0.7);
    border-radius: 15px;
    border: 1px solid rgba(0, 205, 255, 0.18);
}

</style>
""", unsafe_allow_html=True)

# ================= LOAD MODELS =================

@st.cache_resource
def load_models():

    with open(BASE_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open(BASE_DIR / "config.json", "r") as f:
        config = json.load(f)

    rnn = tf.keras.models.load_model(
        MODEL_DIR / "rnn_model.keras"
    )

    lstm = tf.keras.models.load_model(
        MODEL_DIR / "lstm_model.keras"
    )

    return tokenizer, config, rnn, lstm


try:
    tokenizer, config, rnn_model, lstm_model = load_models()

except Exception as e:
    st.error("Model files load nahi ho sakin.")
    st.code(str(e))
    st.stop()

# ================= HERO HEADER =================

st.markdown("""
<div class="main-title">
    <h1>🛍️ Customer Sentiment Analysis AI</h1>
    <p>Intelligent Customer Review Classification Using Deep Learning</p>
    <p>Basic RNN | LSTM | TensorFlow | Keras</p>
</div>
""", unsafe_allow_html=True)

# ================= SENTIMENT ANALYSIS SECTION =================

st.markdown('<div class="section-title">🔍 Analyze Customer Review</div>',
            unsafe_allow_html=True)

left, right = st.columns([1.7, 1], gap="large")

with left:

    st.markdown("### ✍️ Enter Your Review")

    review = st.text_area(
        "Customer Review",
        placeholder="Example: I absolutely love this dress. It is beautiful and comfortable.",
        height=180,
        label_visibility="collapsed"
    )

    st.caption("Enter a customer product review to analyze its sentiment.")

with right:

    st.markdown("### ⚙️ Model Configuration")

    model_name = st.selectbox(
        "Select Deep Learning Model",
        ["LSTM", "Basic RNN"]
    )

    if model_name == "LSTM":
        st.success("LSTM model selected. Best performing model in this project.")
    else:
        st.info("Basic RNN model selected.")

    st.markdown("""
    **Available Models**

    - 🧠 Long Short-Term Memory (LSTM)
    - 🔄 Basic Recurrent Neural Network (RNN)
    """)

st.write("")

# ================= PREDICTION =================

if st.button("🚀 Analyze Sentiment", type="primary",
             use_container_width=True):

    if not review.strip():

        st.warning("Please enter a customer review.")

    else:

        selected_model = (
            lstm_model if model_name == "LSTM"
            else rnn_model
        )

        max_length = int(config.get("max_length", 100))

        sequence = tokenizer.texts_to_sequences([review])

        padded = pad_sequences(
            sequence,
            maxlen=max_length,
            padding="post",
            truncating="post"
        )

        probability = float(
            selected_model.predict(padded, verbose=0)[0][0]
        )

        threshold = 0.5

        if probability >= threshold:
            sentiment = "Positive"
            confidence = probability * 100
            result_class = "positive"
            emoji = "😊"
        else:
            sentiment = "Negative"
            confidence = (1 - probability) * 100
            result_class = "negative"
            emoji = "☹️"

        st.divider()

        st.markdown(
            '<div class="section-title">📈 Sentiment Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="{result_class}">
                    {emoji} {sentiment}
                </div>
                <h2 style="color:#38bdf8 !important; font-weight:800; text-shadow:0 0 10px rgba(56,189,248,0.25);">
                    {confidence:.2f}%
                </h2>
                <p class="result-subtitle">Prediction Confidence</p>
                <p><b>Selected Model:</b> {model_name}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("### Confidence Score")
        st.progress(float(confidence / 100))

        with st.expander("🔎 View Detailed Prediction Information"):

            col1, col2 = st.columns(2)

            col1.metric(
                "Positive Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Negative Probability",
                f"{(1-probability) * 100:.2f}%"
            )

            st.write(f"Decision Threshold: {threshold}")
            st.write(f"Selected Model: {model_name}")

# ================= ABOUT PROJECT =================

st.divider()

st.markdown('<div class="section-title">📌 About This Project</div>',
            unsafe_allow_html=True)

st.markdown("""
This project uses Deep Learning techniques to analyze customer
product reviews and classify them into **Positive** and **Negative**
sentiments.

The application compares two neural network architectures:
**Basic RNN** and **Long Short-Term Memory (LSTM)**.
""")

x, y = st.columns(2)

with x:
    st.markdown("""
    <div class="resource-card">
        <h4>🤖 Deep Learning Models</h4>
        <p>Basic Recurrent Neural Network (RNN)</p>
        <p>Long Short-Term Memory (LSTM)</p>
    </div>
    """, unsafe_allow_html=True)

with y:
    st.markdown("""
    <div class="resource-card">
        <h4>📊 Dataset & Technology</h4>
        <p>Women's Clothing E-Commerce Reviews</p>
        <p>Python | TensorFlow | Keras | Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# ================= PROJECT RESOURCES =================

st.divider()

st.markdown('<div class="section-title">📚 Project Resources</div>',
            unsafe_allow_html=True)

st.write(
    "Explore the dataset, source code, trained models, "
    "project report, and presentation."
)

st.write("")

r1, r2 = st.columns(2)

with r1:
    st.markdown("""
    <div class="resource-card">
        <h4>📊 Dataset & Code Details</h4>
        <p>Access the complete project source code and download the original dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    st.link_button(
        "💻 Dataset & Source Code",
        "https://github.com/muhammad-abdullah306/Customer-Sentiment-Analysis",
        use_container_width=True
    )

    # Excel file creation from original CSV
    @st.cache_data
    def get_excel_file():

        csv_url = "https://raw.githubusercontent.com/muhammad-abdullah306/Customer-Sentiment-Analysis/main/clothing_reviews.csv"

        df = pd.read_csv(csv_url)

        output = BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(
                writer,
                index=False,
                sheet_name="Customer Reviews"
            )

        return output.getvalue()

    try:
        st.download_button(
            label="⬇️ Download Dataset (CSV)",
            data=get_excel_file(),
            file_name="Customer_Sentiment_Dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

    except Exception as e:
        st.error("Dataset download nahi ho saka.")
        st.code(str(e))

with r2:
    st.markdown("""
    <div class="resource-card">
        <h4>🤖 Model Demonstration</h4>
        <p>Enter a customer review, select a model, and analyze
        its predicted sentiment using the trained models.</p>
    </div>
    """, unsafe_allow_html=True)

# ================= PROJECT REPORT & PRESENTATION DOWNLOAD =================

r3, r4 = st.columns(2)

with r3:
    st.markdown("""
    <div class="resource-card">
        <h4>📄 Project Report</h4>
        <p>Download the complete Customer Sentiment Analysis AI project report in Microsoft Word format.</p>
    </div>
    """, unsafe_allow_html=True)

    report_path = BASE_DIR / "Customer_Sentiment_Analysis_Report.docx"

    if report_path.exists():
        with open(report_path, "rb") as file:
            report_data = file.read()

        st.download_button(
            label="📄 Download Project Report (Word)",
            data=report_data,
            file_name="Customer_Sentiment_Analysis_Report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )
    else:
        st.warning("Project Report file not found. Please check the uploaded Word file name.")

with r4:
    st.markdown("""
    <div class="resource-card">
        <h4>📊 Project Presentation</h4>
        <p>Download the Customer Sentiment Analysis AI university presentation in PowerPoint format.</p>
    </div>
    """, unsafe_allow_html=True)

    presentation_path = BASE_DIR / "Customer_Sentiment_Analysis_Presentation.pptx"

    if presentation_path.exists():
        with open(presentation_path, "rb") as file:
            presentation_data = file.read()

        st.download_button(
            label="📊 Download Presentation (PowerPoint)",
            data=presentation_data,
            file_name="Customer_Sentiment_Analysis_Presentation.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            use_container_width=True
        )
    else:
        st.warning("Presentation file not found. Please check the uploaded PowerPoint file name.")

    st.link_button(
        "▶️ Watch Project Video",
        "https://www.youtube.com/",
        use_container_width=True
    )

# ================= SOCIAL LINKS =================

st.divider()

st.markdown('<div class="section-title">🌐 Connect & Explore</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.link_button(
        "💻 GitHub Source Code",
        "https://github.com/muhammad-abdullah306/Customer-Sentiment-Analysis",
        use_container_width=True
    )

with col2:
    st.link_button(
        "🔗 LinkedIn Profile",
        "https://www.linkedin.com/in/muhammad-abdullah-908a80447/",
        use_container_width=True
    )

# ================= FOOTER =================

st.divider()

st.markdown("""
<div class="footer">
    <b>Customer Sentiment Analysis AI</b><br>
    Deep Learning Course Project | RNN & LSTM<br>
    Developed with Python, TensorFlow and Streamlit
</div>
""", unsafe_allow_html=True)
