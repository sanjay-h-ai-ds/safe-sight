import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
import av
import cv2
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import datetime
import time

st.set_page_config(page_title="Safe Sight CCTV Monitoring", layout="centered")

# Match your desktop UI theme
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
    .cam-label {
        background-color: #000000;
        color: #ffffff;
        text-align: center;
        font-family: Arial, sans-serif;
        font-size: 20px;
        font-weight: bold;
        padding: 8px;
        margin-top: -6px;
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

class SafeSightProcessor(VideoTransformerBase):
    def __init__(self):
        self.last_scan_time = 0
        self.current_status = "safe"  # "safe", "warning", or "danger"

    def analyze_frame(self, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        labels = ['violent scene', 'non-violent scene']
        inputs = clip_processor(text=labels, images=image, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)
        return probs[0][0].item()

    def overlay_text(self, frame, text=None, border_color="green"):
        height, width, _ = frame.shape
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)

        if text:
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.5, 6)[0]
            text_x = (width - text_size[0]) // 2
            text_y = (height + text_size[1]) // 2
            text_color = (0, 0, 255) if text == "DANGER!" else (0, 255, 255)
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2.5, text_color, 6, cv2.LINE_AA)

        if border_color == "red":
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 0, 255), 15)
        elif border_color == "yellow":
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 255, 255), 15)
        else:
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 255, 0), 15)

        return frame

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        now_sec = time.time()

        # Scan every 0.4s (matching FRAME_FREQUENCY in main.py) while keeping video smooth
        if now_sec - self.last_scan_time >= 0.4:
            self.last_scan_time = now_sec
            violent_prob = self.analyze_frame(img)
            if violent_prob >= HIGH_PROB_THRESHOLD:
                self.current_status = "danger"
            elif violent_prob >= MEDIUM_PROB_THRESHOLD:
                self.current_status = "warning"
            else:
                self.current_status = "safe"

        if self.current_status == "danger":
            img = self.overlay_text(img, "DANGER!", border_color="red")
        elif self.current_status == "warning":
            img = self.overlay_text(img, "WARNING", border_color="yellow")
        else:
            img = self.overlay_text(img, border_color="green")

        return av.VideoFrame.from_ndarray(img, format="bgr24")

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="safe-sight-cam",
    video_processor_factory=SafeSightProcessor,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)
st.markdown('<div class="cam-label">Cam 1</div>', unsafe_allow_html=True)
