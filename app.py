import streamlit as st
import cv2
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import datetime
import tempfile
import base64

st.set_page_config(page_title="Safe Sight CCTV Monitoring", layout="centered")
st.title("🛡️ Safe Sight CCTV Monitoring")

# Status legend matching your desktop UI
col1, col2, col3 = st.columns(3)
col1.markdown("🔴 **Danger** (`≥ 0.80`)")
col2.markdown("🟡 **Warning** (`0.60 – 0.79`)")
col3.markdown("🟢 **Safe** (`< 0.60`)")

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
    cv2.putText(frame, now, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    if text:
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5)[0]
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        text_color = (0, 0, 255) if text == "DANGER!" else (0, 255, 255)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2.2, text_color, 5, cv2.LINE_AA)

    color_map = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0)}
    cv2.rectangle(frame, (5, 5), (width - 5, height - 5), color_map[border_color], 12)
    return frame

def trigger_browser_audio(mp3_file):
    try:
        with open(mp3_file, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        audio_html = f'<audio autoplay><source src="data:audio/mp3;base64,{b64}" type="audio/mp3"></audio>'
        st.markdown(audio_html, unsafe_allow_html=True)
    except FileNotFoundError:
        pass

uploaded_video = st.file_uploader("Upload a CCTV video clip (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_video.read())
    cap = cv2.VideoCapture(tfile.name)

    frame_placeholder = st.empty()
    alert_placeholder = st.empty()
    last_alert = None
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        # Process every 6th frame so web playback stays smooth on cloud CPUs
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

        rgb_out = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb_out, caption=f"Cam 1 | Violence Probability: {violent_prob:.2f}", use_container_width=True)

    cap.release()
    st.success("Video stream analysis complete.")
