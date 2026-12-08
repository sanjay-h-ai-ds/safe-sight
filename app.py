import streamlit as st
import cv2
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import datetime
import tempfile
import base64

st.set_page_config(page_title="Safe Sight CCTV Monitoring", layout="centered")

# Match your original Tkinter light theme & black camera frame
st.markdown("""
    <style>
    .stApp {
        background-color: #f0f0f0;
        color: #000000;
    }
    .main-title {
        text-align: center;
        font-family: Arial, sans-serif;
        font-size: 32px;
        font-weight: bold;
        color: #000000;
        margin-bottom: 10px;
    }
    .status-bar {
        display: flex;
        justify-content: center;
        gap: 35px;
        background-color: #ffffff;
        padding: 10px 25px;
        border-radius: 6px;
        width: fit-content;
        margin: 0 auto 20px auto;
        font-family: Arial, sans-serif;
        font-size: 18px;
        color: #000000;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
    .cam-box {
        background-color: #000000;
        padding: 12px 12px 6px 12px;
        border: 4px solid #333333;
        text-align: center;
    }
    .cam-label {
        color: #ffffff;
        font-family: Arial, sans-serif;
        font-size: 20px;
        font-weight: bold;
        padding: 8px 0 4px 0;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Safe Sight CCTV Monitoring</div>', unsafe_allow_html=True)
st.markdown("""
    <div class="status-bar">
        <span><span style="color:red; font-size:22px;">●</span> Danger</span>
        <span><span style="color:#e6c200; font-size:22px;">●</span> Warning</span>
        <span><span style="color:green; font-size:22px;">●</span> Safe</span>
    </div>
""", unsafe_allow_html=True)

HIGH_PROB_THRESHOLD = 0.8
MEDIUM_PROB_THRESHOLD = 0.6

@st.cache_resource
def load_clip():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    return processor, model, device

clip_processor, clip_model, device = load_clip()

def analyze_frame(image):
    labels = ['violent scene', 'non-violent scene']
    inputs = clip_processor(text=labels, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
    return {labels[i]: probs[0][i].item() for i in range(len(labels))}

def overlay_text(frame, text=None, border_color="green"):
    height, width, _ = frame.shape
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, now, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)

    if text:
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.5, 6)[0]
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        text_color = (0, 0, 255) if text == "DANGER!" else (0, 255, 255)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2.5, text_color, 6, cv2.LINE_AA)

    color_map = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0)}
    cv2.rectangle(frame, (5, 5), (width - 5, height - 5), color_map[border_color], 15)
    return frame

def trigger_browser_audio(mp3_file):
    try:
        with open(mp3_file, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(f'<audio autoplay><source src="data:audio/mp3;base64,{b64}" type="audio/mp3"></audio>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass

mode = st.radio("Select Camera Source:", ["Live Webcam (Cam 1)", "Test Video Clip"], horizontal=True)

if mode == "Live Webcam (Cam 1)":
    cam_photo = st.camera_input("Allow camera access to capture & analyze live feed")
    if cam_photo is not None:
        file_bytes = np.asarray(bytearray(cam_photo.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        probs = analyze_frame(pil_img)
        violent_prob = probs.get("violent scene", 0)

        if violent_prob >= HIGH_PROB_THRESHOLD:
            frame = overlay_text(frame, "DANGER!", border_color="red")
            trigger_browser_audio("cyber-alarms-synthesized-116358.mp3")
        elif violent_prob >= MEDIUM_PROB_THRESHOLD:
            frame = overlay_text(frame, "WARNING", border_color="yellow")
            trigger_browser_audio("alert-109578.mp3")
        else:
            frame = overlay_text(frame, border_color="green")

        st.markdown('<div class="cam-box">', unsafe_allow_html=True)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown('<div class="cam-label">Cam 1</div></div>', unsafe_allow_html=True)

else:
    uploaded_video = st.file_uploader("Upload CCTV test clip (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        cap = cv2.VideoCapture(tfile.name)

        st.markdown('<div class="cam-box">', unsafe_allow_html=True)
        frame_placeholder = st.empty()
        st.markdown('<div class="cam-label">Cam 1</div></div>', unsafe_allow_html=True)
        alert_placeholder = st.empty()
        last_alert = None
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % 6 != 0:
                continue

            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            probs = analyze_frame(pil_img)
            violent_prob = probs.get("violent scene", 0)

            if violent_prob >= HIGH_PROB_THRESHOLD:
                frame = overlay_text(frame, "DANGER!", border_color="red")
                if last_alert != "danger":
                    with alert_placeholder:
                        trigger_browser_audio("cyber-alarms-synthesized-116358.mp3")
                    last_alert = "danger"
            elif violent_prob >= MEDIUM_PROB_THRESHOLD:
                frame = overlay_text(frame, "WARNING", border_color="yellow")
                if last_alert != "warning":
                    with alert_placeholder:
                        trigger_browser_audio("alert-109578.mp3")
                    last_alert = "warning"
            else:
                frame = overlay_text(frame, border_color="green")
                last_alert = "safe"

            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

        cap.release()
