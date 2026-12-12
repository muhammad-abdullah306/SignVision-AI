import json
import io
import base64
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# Page Configuration
st.set_page_config(
    page_title="SignVision AI",
    page_icon="🤟",
    layout="wide"
)


# CUSTOM CSS DESIGN ONLY
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #f4f8ff 0%, #e8f1ff 50%, #f8fbff 100%);
}

/* Main Container */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main Title */
h1 {
    color: #073b78 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

/* Section Headings */
h2, h3 {
    color: #104b89 !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p {
    color: #334b68;
}

/* Buttons */
div.stButton > button,
div.stLinkButton > a,
div.stDownloadButton > button {
    background: linear-gradient(110deg, #0756b9, #1686df);
    color: white !important;
    border: none;
    border-radius: 12px;
    font-weight: 650;
    transition: all 0.25s ease;
    box-shadow: 0 5px 14px rgba(0, 75, 160, 0.14);
}

div.stButton > button:hover,
div.stLinkButton > a:hover,
div.stDownloadButton > button:hover {
    background: linear-gradient(110deg, #063d83, #0873c9);
    color: white !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(0, 75, 160, 0.23);
}

/* File Upload */
div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #5799df;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 5px 18px rgba(0, 60, 130, 0.06);
}

/* Metrics */
div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #d9e8fa;
    box-shadow: 0 6px 18px rgba(0, 60, 130, 0.07);
}

/* Confidence Percentage - Blue Color */
.confidence-value {
    color: #1686df !important;
    font-size: 32px;
    font-weight: 800;
    text-shadow: 0 0 12px rgba(22, 134, 223, 0.22);
}

/* Uploaded Image */
div[data-testid="stImage"] img {
    border-radius: 16px;
    border: 2px solid #dceaff;
    max-width: 100%;
    height: auto;
}

/* Information and Success Messages */
div[data-testid="stAlert"] {
    border-radius: 13px;
}

/* Progress Bar */
div[data-testid="stProgressBar"] > div {
    background-color: #d8e8fa;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #0756b9, #27a1ed);
}

/* Horizontal Dividers */
hr {
    border-color: #cbdcf0;
    margin-top: 25px;
    margin-bottom: 25px;
}

/* Footer */
.stCaption {
    color: #66809e;
}

/* Resource Link Buttons */
div.stLinkButton {
    border-radius: 12px;
}

/* Smooth appearance */
[data-testid="stVerticalBlock"] {
    gap: 1rem;
}

</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "signvision_model.keras"
LABELS_PATH = BASE_DIR / "class_names.json"


# Load AI Model
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("AI model file not found!")

    return tf.keras.models.load_model(MODEL_PATH)


# Load Class Labels
@st.cache_data
def load_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError("Class labels file not found!")

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Header
st.title("🤟 SignVision AI")
st.subheader("Sign Language Alphabet Recognition System")

st.write(
    "Upload an image of a hand gesture "
    "and let AI recognize the sign."
)

st.divider()


# Check required files and load model
try:
    model = load_model()
    class_names = load_labels()

except Exception as e:
    st.error(f"Application loading error: {e}")
    st.stop()


# Image Upload
uploaded_file = st.file_uploader(
    "Upload Hand Gesture Image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    try:
        # Read uploaded image safely
        image_bytes = uploaded_file.getvalue()

        # Convert image into RGB format
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Fully load image into memory
        image.load()

        col1, col2 = st.columns(2)

        with col1:

            # Convert image to PNG
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")

            # Convert PNG to Base64
            image_base64 = base64.b64encode(
                image_buffer.getvalue()
            ).decode("utf-8")

            # Display image directly in browser
            st.markdown(
                f"""
                <div style="
                    width: 100%;
                    display: flex;
                    justify-content: center;
                ">
                    <img
                        src="data:image/png;base64,{image_base64}"
                        alt="Uploaded Hand Gesture"
                        style="
                            width: 100%;
                            max-width: 500px;
                            height: auto;
                            border-radius: 16px;
                            border: 2px solid #dceaff;
                            object-fit: contain;
                        "
                    />
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption("Uploaded Hand Gesture")

        with col2:

            st.subheader("AI Prediction")

            if st.button("Recognize Sign", type="primary"):

                with st.spinner("AI is analyzing your image..."):

                    # Same preprocessing as original backend
                    processed_image = image.resize((160, 160))

                    image_array = np.asarray(
                        processed_image,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    # Model Prediction
                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    best_index = int(np.argmax(predictions))

                    predicted_sign = class_names[best_index]

                    confidence = float(
                        predictions[best_index]
                    ) * 100

                st.success("Prediction Completed!")

                st.metric(
                    "Predicted Sign",
                    str(predicted_sign)
                )

                # Confidence Percentage - Blue Color
                st.markdown(
                    f'''
                    <div style="
                        background: white;
                        padding: 20px;
                        border-radius: 16px;
                        border: 1px solid #d9e8fa;
                        box-shadow: 0 6px 18px rgba(0, 60, 130, 0.07);
                    ">
                        <p style="color: #334b68; margin-bottom: 8px;">
                            Confidence
                        </p>
                        <div class="confidence-value">
                            {confidence:.2f}%
                        </div>
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.caption(
                    "Prediction generated by MobileNetV2"
                )

    except (UnidentifiedImageError, OSError):
        st.error("Invalid image. Please upload a valid image.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

else:
    st.info("Please upload a JPG, PNG, or WEBP image to begin.")


st.divider()

st.caption("SignVision AI | Deep Learning Project | BSCS")


# PROJECT RESOURCES
st.divider()

st.header("📚 Project Resources")

st.write(
    "Explore the dataset, source code, model demonstration, "
    "project report, and presentation for SignVision AI."
)


# Resource 1: Dataset and Code
st.subheader("Dataset & Code Details")

col1, col2 = st.columns(2)

with col1:
    st.link_button(
        "View Dataset & Code",
        "https://github.com/muhammad-abdullah306/SignVision-AI",
        use_container_width=True
    )

with col2:
    st.link_button(
        "Download ASL Dataset",
        "https://www.kaggle.com/datasets/grassknoted/asl-alphabet/download",
        use_container_width=True
    )


st.divider()


# Resource 2: Model Demo
st.subheader("🤖 Model Predictions / Demonstration")

st.write(
    "Upload a hand-sign image in the recognition section "
    "and test the trained model."
)

st.info("Model demonstration is available above in this page.")


st.divider()


# Resource 3: Project Report
st.subheader("📄 Project Report")

report_path = BASE_DIR / "SignVision_AI_Project_Report.docx"

if report_path.exists():

    with open(report_path, "rb") as f:

        st.download_button(
            "Download Project Report",
            data=f.read(),
            file_name="SignVision_AI_Project_Report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

else:
    st.warning("Project report file not found.")


st.divider()


# Resource 4: Presentation and YouTube
st.subheader("🎥 Presentation & YouTube Video")

ppt_path = BASE_DIR / "SignVision-AI.pptx"

if ppt_path.exists():

    with open(ppt_path, "rb") as f:

        st.download_button(
            "View / Download Presentation",
            data=f.read(),
            file_name="SignVision-AI.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation"
        )

else:
    st.warning("Presentation file not found.")


st.link_button(
    "Watch YouTube Video",
    "https://youtu.be/Fv7TCbgCf78"
)


st.divider()


# Resource 5: GitHub and LinkedIn
st.subheader("🌐 GitHub & LinkedIn")

col1, col2 = st.columns(2)

with col1:
    st.link_button(
        "Open GitHub",
        "https://github.com/muhammad-abdullah306/SignVision-AI",
        use_container_width=True
    )

with col2:
    st.link_button(
        "Visit My LinkedIn",
        "https://www.linkedin.com/in/muhammad-abdullah-908a80447/",
        use_container_width=True
    )


st.divider()

st.caption("SignVision AI | Deep Learning Project | BSCS")
