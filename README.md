# 🛡️ Safe Sight — Real-Time CCTV Violence Detection System

An AI-powered real-time CCTV surveillance and anomaly detection desktop application built using **Python**, **OpenAI CLIP (`clip-vit-base-patch32`)**, **PyTorch**, **OpenCV**, and **Tkinter**.

## 🚀 Key Features
- **Live IP Stream Ingestion:** Connects to live camera feeds (RTSP / HTTP IP Webcam streams) via OpenCV for continuous frame capture.
- **Zero-Shot Vision-Language Classification:** Uses Hugging Face `transformers` (`openai/clip-vit-base-patch32`) on GPU/CPU to compute real-time probability scores between `violent scene` and `non-violent scene`.
- **Three-Tier Threat Alerting:**
  - 🟢 **Safe (`< 0.60`):** Green bounding frame with live timestamp overlay.
  - 🟡 **Warning (`0.60 – 0.79`):** Yellow warning border, on-screen `WARNING` alert, and warning audio cue (`alert-109578.mp3`).
  - 🔴 **Danger (`≥ 0.80`):** Red alert border, `DANGER!` overlay, and synthesized alarm trigger (`cyber-alarms-synthesized-116358.mp3`).
- **Multi-Camera Dashboard:** Live Tkinter GUI displaying real-time status indicators and camera feeds.

## 🛠️ Tech Stack
- **Language:** Python 3
- **Deep Learning & Vision:** PyTorch, Hugging Face Transformers (`CLIPModel`, `CLIPProcessor`), OpenCV (`cv2`), Pillow (`PIL`), NumPy
- **GUI & Audio Alerts:** Tkinter, Pygame Mixer

## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/sanjay-h-ai-ds/safe-sight.git](https://github.com/sanjay-h-ai-ds/safe-sight.git)
   cd safe-sight
