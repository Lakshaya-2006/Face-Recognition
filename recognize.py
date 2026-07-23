import cv2
import os
import json
import pandas as pd
from datetime import datetime

# -----------------------------------
# Load Face Detector
# -----------------------------------
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)

# -----------------------------------
# Load Trained Model
# -----------------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# -----------------------------------
# Load Labels
# -----------------------------------
with open("trainer/labels.json", "r") as f:
    label_ids = json.load(f)

# Convert {name:id} → {id:name}
labels = {v: k for k, v in label_ids.items()}

# -----------------------------------
# Attendance File
# -----------------------------------
os.makedirs("attendance", exist_ok=True)

attendance_file = "attendance/attendance.csv"

if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(attendance_file, index=False)

# -----------------------------------
# Attendance Function
# -----------------------------------
def mark_attendance(name):

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    df = pd.read_csv(attendance_file)

    already = df[
        (df["Name"] == name) &
        (df["Date"] == today)
    ]

    if len(already) == 0:

        df.loc[len(df)] = [
            name,
            today,
            current_time
        ]

        df.to_csv(attendance_file, index=False)

        print(f"{name} Attendance Marked")

# -----------------------------------
# Webcam
# -----------------------------------
camera = cv2.VideoCapture(0)

print("Face Recognition Started...")
print("Press Q to Quit")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100,100)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        id_, confidence = recognizer.predict(face)

        # Lower confidence is better
        if confidence < 70:

            name = labels.get(id_, "Unknown")

            mark_attendance(name)

            color = (0,255,0)

            text = f"{name} ({confidence:.1f})"

        else:

            name = "Unknown"

            color = (0,0,255)

            text = "Unknown"

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            text,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()