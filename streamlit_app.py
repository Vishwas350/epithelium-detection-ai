import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import json
import difflib
import re

# Load model & data
MODEL_PATH = "models/skin_model_final_3.keras"
FAQ_PATH = "data/faq-chatbot-skin.json"

model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = {
    0: "akiec", 1: "bcc", 2: "bkl", 3: "df", 4: "mel", 5: "nv", 6: "vasc"
}
CLASS_DESC = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesion"
}

# Load FAQ data
with open(FAQ_PATH, "r", encoding="utf-8") as f:
    faq_data = json.load(f)

# Function to clean user input for chatbot
def clean_text(text):
    return re.sub(r"[^\w\s]", "", text.lower())

def chatbot_response(user_input):
    cleaned_input = clean_text(user_input)
    if any(bad in cleaned_input for bad in faq_data.get("blacklist", [])):
        return "Please use polite language."

    questions = []
    q_to_a = {}
    for cat, qas in faq_data.items():
        if cat == "blacklist": continue
        for qa in qas:
            q_clean = clean_text(qa["question"])
            questions.append(q_clean)
            q_to_a[q_clean] = qa["answer"]

    matches = difflib.get_close_matches(cleaned_input, questions, n=1, cutoff=0.6)
    return q_to_a[matches[0]] if matches else "Sorry, I don't understand that question."

# Streamlit UI
st.set_page_config("DermaBot - Skin Disease Detection", layout="wide")

# Sidebar (Home and Feature Selection)
with st.sidebar:
    st.image("assets/logo-dermabot.png", caption="DermaBot - Skin Disease Detection", use_container_width=True)
    st.title("Welcome to **DermaBot**")

    st.markdown("""
    The **DermaBot** application is designed to assist you in detecting skin diseases and providing educational information about skin health.

    🌟 **Main features of DermaBot**:
    - **Image Detection**: Upload your skin image and let DermaBot predict the type of skin disease.
    - **Chatbot FAQ**: Ask questions about skin diseases and get answers from our chatbot.
    """)

    # Feature selection (using radio button)
    feature = st.radio("Choose Feature", ["📸 Image Detection", "💬 Chatbot FAQ"])

# Main Content (Tabs for Image Detection & Chatbot FAQ)
if feature == "📸 Image Detection":
    st.title("EPITHELIUM DETECTION")
    st.markdown("""
    **Upload your skin image to detect the type of skin disease.**  
    The system will provide a prediction based on the uploaded image.
    """)

    file = st.file_uploader("Choose an image (jpg/png)", type=["jpg", "jpeg", "png"])

    if file:
        try:
            # Process image
            img = Image.open(file).convert("RGB").resize((224, 224))
            st.image(img, caption="Uploaded Image", width=300)

            # Prepare image for prediction
            img_arr = np.expand_dims(np.array(img) / 255.0, axis=0)
            pred = model.predict(img_arr)
            class_id = int(np.argmax(pred))
            confidence = float(np.max(pred))

            class_code = CLASS_NAMES[class_id]
            st.success(f"🧠 Prediction: {CLASS_DESC[class_code]} (`{class_code}`)")
            st.metric(label="Confidence", value=f"{confidence*100:.2f} %")

            with st.expander("ℹ️ About this result"):
                st.markdown(f"""
                **{CLASS_DESC[class_code]}** is a type of skin disease that can be identified by certain characteristics.  
                This is just an initial prediction — please consult a dermatologist for an official diagnosis.
                """)
        except Exception as e:
            st.error(f"❌ Failed to process image. Error: {str(e)}")

elif feature == "💬 Chatbot FAQ":
    st.title("Skin FAQ Chatbot")
    st.markdown("""
    **Ask about skin diseases!**  
    Get information through our chatbot that will answer your questions.
    """)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_question = st.text_input("Ask something...")

    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("Send") and user_question:
            answer = chatbot_response(user_question)
            st.session_state.chat_history.append((user_question, answer))
    with col2:
        if st.button("🔄 Reset Chat"):
            st.session_state.chat_history = []

    for q, a in reversed(st.session_state.chat_history):
        st.markdown(f"**🧑 You:** {q}")
        st.markdown(f"**🤖 Bot:** {a}")
        st.markdown("---")
