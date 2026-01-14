# =========================
# Import Required Libraries
# =========================
import json
import cv2
import numpy as np
import math
import re
import os
import sqlite3
from datetime import datetime

# ---------- EasyOCR ----------
import easyocr
ocr = easyocr.Reader(['en'], gpu=False)

# ---------- YOLOv10 Fix ----------
import torch
from ultralytics.nn.tasks import YOLOv10DetectionModel
from ultralytics import YOLOv10

torch.serialization.add_safe_globals([YOLOv10DetectionModel])

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =========================
# Video & Model Setup
# =========================
cap = cv2.VideoCapture("data/carLicence4.mp4")
model = YOLOv10("weights/best.pt")

count = 0
className = ["License"]

# =========================
# OCR Function (EasyOCR)
# =========================
def paddle_ocr(frame, x1, y1, x2, y2):
    crop = frame[y1:y2, x1:x2]

    results = ocr.readtext(crop)

    text = ""
    for bbox, txt, score in results:
        if score > 0.6:
            text += txt

    text = re.sub(r'[\W]', '', text)
    text = text.replace("O", "0")

    return text

# =========================
# JSON & Database Functions
# =========================
def save_json(license_plates, startTime, endTime):
    interval_data = {
        "Start Time": startTime.isoformat(),
        "End Time": endTime.isoformat(),
        "License Plate": list(license_plates)
    }

    os.makedirs("json", exist_ok=True)
    interval_file_path = "json/output_" + datetime.now().strftime("%Y%m%d%H%M%S") + ".json"

    with open(interval_file_path, 'w') as f:
        json.dump(interval_data, f, indent=2)

    cummulative_file_path = "json/LicensePlateData.json"
    if os.path.exists(cummulative_file_path):
        with open(cummulative_file_path, 'r') as f:
            existing_data = json.load(f)
    else:
        existing_data = []

    existing_data.append(interval_data)

    with open(cummulative_file_path, 'w') as f:
        json.dump(existing_data, f, indent=2)

    save_to_database(license_plates, startTime, endTime)

def save_to_database(license_plates, start_time, end_time):
    conn = sqlite3.connect('licensePlatesDatabase.db')
    cursor = conn.cursor()

    for plate in license_plates:
        cursor.execute('''
            INSERT INTO LicensePlates(start_time, end_time, license_plate)
            VALUES (?, ?, ?)
        ''', (start_time.isoformat(), end_time.isoformat(), plate))

    conn.commit()
    conn.close()

# =========================
# Main Loop
# =========================
startTime = datetime.now()
license_plates = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    currentTime = datetime.now()
    count += 1
    print(f"Frame Number: {count}")

    results = model.predict(frame, conf=0.45)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            label = paddle_ocr(frame, x1, y1, x2, y2)
            if label:
                license_plates.add(label)

            textSize = cv2.getTextSize(label, 0, 0.5, 2)[0]
            c2 = x1 + textSize[0], y1 - textSize[1] - 3
            cv2.rectangle(frame, (x1, y1), c2, (255, 0, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 2),
                        0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if (currentTime - startTime).seconds >= 20:
        save_json(license_plates, startTime, currentTime)
        startTime = currentTime
        license_plates.clear()

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('1'):
        break

cap.release()
cv2.destroyAllWindows()
