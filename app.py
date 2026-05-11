import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import gdown
import torchvision.models as models
import torch.nn as nn

# ==============================
# ⚙️ PAGE CONFIG
# ==============================
st.set_page_config(page_title="AI Medical Diagnosis", layout="centered")

# ==============================
# 📥 MODEL SETUP
# ==============================
MODEL_PATH = "model.pth"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        try:
            # ✅ YOUR FIXED GOOGLE DRIVE LINK
            url = "https://drive.google.com/uc?id=1fPe4xH8scO-3O-pjIA6EguFaUByTKjsM"
            gdown.download(url, MODEL_PATH, quiet=False)
        except Exception as e:
            st.error("❌ Model download failed. Check Google Drive sharing settings.")
            st.stop()

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    except Exception as e:
        st.error("❌ Model loading failed.")
        st.stop()

    model.eval()
    return model

model = load_model()

# ==============================
# 🖼️ IMAGE TRANSFORM
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ==============================
# 🎨 UI
# ==============================
st.title("🩺 AI Medical Diagnosis System")
st.markdown("### Upload a Chest X-ray Image")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

# ==============================
# 🔍 PREDICTION
# ==============================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = transform(image).unsqueeze(0)

    with st.spinner("Analyzing image... 🔍"):
        with torch.no_grad():
            outputs = model(img)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

    classes = ["Normal", "COVID"]
    result = classes[predicted.item()]
    conf_percent = confidence.item() * 100

    # ==============================
    # 📊 RESULT
    # ==============================
    st.success(f"Prediction: {result}")
    st.progress(int(conf_percent))
    st.write(f"Confidence: {conf_percent:.2f}%")

    if result == "COVID":
        st.error("⚠️ Possible COVID-19 detected. Please consult a doctor.")
    else:
        st.info("✅ No signs of COVID detected.")

# ==============================
# 📌 FOOTER
# ==============================
st.markdown("---")
st.caption("Developed using AI | For educational purposes only")