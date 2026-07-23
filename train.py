import cv2
import os
import numpy as np
import json

# -------------------------------
# Create Trainer Folder
# -------------------------------
os.makedirs("trainer", exist_ok=True)

# -------------------------------
# Load Face Detector
# -------------------------------
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_detector = cv2.CascadeClassifier(cascade_path)

# -------------------------------
# Create LBPH Recognizer
# -------------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

label_ids = {}
current_id = 0

dataset_path = "dataset"

print("Scanning dataset...\n")

# -------------------------------
# Read Dataset
# -------------------------------
for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    # Assign unique numeric ID
    if person_name not in label_ids:
        label_ids[person_name] = current_id
        current_id += 1

    label = label_ids[person_name]

    print(f"Reading images of {person_name}")

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detected_faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5
        )

        for (x, y, w, h) in detected_faces:

            face = gray[y:y+h, x:x+w]

            faces.append(face)
            labels.append(label)

print("\nTraining model...")

recognizer.train(faces, np.array(labels))

recognizer.save("trainer/trainer.yml")

# -------------------------------
# Save Label Mapping
# -------------------------------
with open("trainer/labels.json", "w") as f:
    json.dump(label_ids, f)

print("\n===================================")
print("Training Completed Successfully!")
print("Model saved to : trainer/trainer.yml")
print("Labels saved to: trainer/labels.json")
print(f"Total Persons : {len(label_ids)}")
print(f"Total Faces   : {len(faces)}")
print("===================================")