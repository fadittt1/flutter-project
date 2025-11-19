import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 model (detects people, knives, guns, etc.)
model = YOLO("yolov8n.pt")  # Use yolov8s.pt for more accuracy but slower

# Classes YOLO can detect (from COCO dataset)
VIOLENT_OBJECTS = {"knife", "gun"}
PERSON_CLASS = "person"

# Thresholds
MIN_CONF = 0.4  # Confidence for detection
MIN_RED_RATIO = 0.08  # Red pixels indicating blood

def detect_violence_yolo(image_path):
    img = cv2.imread(image_path)

    # Run YOLO detection
    results = model(img, verbose=False)[0]

    has_person = False
    has_weapon = False

    for box in results.boxes:
        cls = int(box.cls[0])
        label = results.names[cls]
        conf = float(box.conf[0])

        if conf > MIN_CONF:
            if label == PERSON_CLASS:
                has_person = True
            if label in VIOLENT_OBJECTS:
                has_weapon = True

    # Blood detection (red color ratio in image)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2

    red_pixels = np.sum(red_mask > 0)
    total_pixels = img.shape[0] * img.shape[1]
    red_ratio = red_pixels / total_pixels

    # Decision logic
    if has_weapon and has_person:
        return "violent"
    if red_ratio > MIN_RED_RATIO:
        return "violent"
    return "safe"

def upload_image():
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not file_path:
        return

    img = Image.open(file_path)
    img.thumbnail((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    img_label.config(image=img_tk)
    img_label.image = img_tk

    result = detect_violence_yolo(file_path)

    if result == "violent":
        messagebox.showwarning("⚠ Result", "⚠ Violence detected! Image not approved.")
    else:
        messagebox.showinfo("✅ Result", "✅ This image is safe and approved!")

# UI
root = tk.Tk()
root.title("Violence Detection App")
root.geometry("420x520")
root.resizable(False, False)

title_label = tk.Label(root, text="Violence Image Detector", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

img_label = tk.Label(root)
img_label.pack(pady=10)

upload_button = tk.Button(root, text="Upload Image", command=upload_image,
                          font=("Arial", 12), bg="#4CAF50", fg="white")
upload_button.pack(pady=20)

root.mainloop()


# commands to start the model

# cd C:\Users\fadi
# .\nsfw_env\Scripts\Activate.ps1
# cd C:\Users\fadi\Desktop
# python picdetect.py