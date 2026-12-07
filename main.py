import threading
import queue
import time
import cv2
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import tkinter as tk
from PIL import ImageTk, Image
import pygame
import datetime

# Setup for GPU/CPU
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f'Using device: {device}')

# Constants
HIGH_PROB_THRESHOLD = 0.8
MEDIUM_PROB_THRESHOLD = 0.6
FRAME_FREQUENCY = 0.4  # seconds
ALERT_LENGTH = 5  # Alert duration in seconds

# Define Video Stream URLs
VIDEO_STREAMS = [
    "http://192.168.167.95:8080/video"
   # "http://192.168.17.20:8080/video"
    
]

output_queue = queue.Queue()

# Load CLIP model
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

def get_frame_from_live_stream(url):
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"Error: Could not open video stream {url}")
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return frame

def analyze_frame(image):
    labels = ['violent scene', 'non-violent scene']
    inputs = clip_processor(text=labels, images=image, return_tensors="pt", padding=True).to(device)
    outputs = clip_model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)
    return {labels[i]: probs[0][i].item() for i in range(len(labels))}

def play_alert_sound(file):
    pygame.mixer.init()
    pygame.mixer.music.load(file)
    pygame.mixer.music.play()

class Application(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.master = master
        self.pack(expand=True, fill=tk.BOTH)
        self.video_labels = []  
        self.create_widgets()
        self.update_video_stream()
    
    def create_widgets(self):
        self.master.configure()
        title_label = tk.Label(self, text="Safe Sight CCTV Monitoring", font=("Arial", 24, "bold"), fg="black")
        title_label.pack(pady=10)
        
        status_frame = tk.Frame(self)
        status_frame.pack(pady=10)

        tk.Label(status_frame, text="●", fg="red", font=("Arial", 18, "bold")).grid(row=0, column=0, padx=5)
        tk.Label(status_frame, text="Danger", fg="black", bg="white", font=("Arial", 14)).grid(row=0, column=1, padx=10)
        
        tk.Label(status_frame, text="●", fg="yellow", font=("Arial", 18, "bold")).grid(row=0, column=2, padx=5)
        tk.Label(status_frame, text="Warning", fg="black", bg="white", font=("Arial", 14)).grid(row=0, column=3, padx=10)
        
        tk.Label(status_frame, text="●", fg="green", font=("Arial", 18, "bold")).grid(row=0, column=4, padx=5)
        tk.Label(status_frame, text="Safe", fg="black", bg="white", font=("Arial", 14)).grid(row=0, column=5, padx=10)

        for i in range(len(VIDEO_STREAMS)):
            frame = tk.Frame(self, bg='black', relief=tk.SUNKEN, bd=5)
            frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10, pady=10)
            label = tk.Label(frame, bg='black')
            label.pack(expand=True, fill=tk.BOTH)
            cam_label = tk.Label(frame, text=f"Cam {i+1}", font=("Arial", 16, "bold"), fg="white", bg="black")
            cam_label.pack()
            self.video_labels.append(label)

    def overlay_text(self, frame, text=None, border_color="green"):
        height, width, _ = frame.shape
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, now, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        
        if text:
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 3, 6)[0]  
            text_x = (width - text_size[0]) // 2
            text_y = (height + text_size[1]) // 2
            text_color = (0, 0, 255) if text == "DANGER!" else (0, 255, 255)
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 3, text_color, 6, cv2.LINE_AA)
        
        if border_color == "red":
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 0, 255), 15)
        elif border_color == "yellow":
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 255, 255), 15)
        else:
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 255, 0), 15)
        
        return frame

    def update_video_stream(self):
        for i, url in enumerate(VIDEO_STREAMS):
            frame = get_frame_from_live_stream(url)
            if frame is not None:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                probs = analyze_frame(image)
                violent_prob = probs.get("violent scene", 0)
                
                if violent_prob >= HIGH_PROB_THRESHOLD:
                    frame = self.overlay_text(frame, "DANGER!", border_color="red")
                    play_alert_sound("cyber-alarms-synthesized-116358.mp3")
                elif violent_prob >= MEDIUM_PROB_THRESHOLD:
                    frame = self.overlay_text(frame, "WARNING", border_color="yellow")
                    play_alert_sound("alert-109578.mp3")
                else:
                    frame = self.overlay_text(frame, border_color="green")
                
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame).resize((640, 360))
                tk_img = ImageTk.PhotoImage(img)
                self.video_labels[i].configure(image=tk_img)
                self.video_labels[i].image = tk_img
        
        self.after(30, self.update_video_stream)

root = tk.Tk()
root.title("Safe Sight CCTV Monitoring")
app = Application(master=root)
app.mainloop()




