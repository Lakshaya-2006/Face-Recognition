import cv2
import os

# -----------------------------
# Load Haar Cascade
# -----------------------------
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)

# -----------------------------
# Get Person Name
# -----------------------------
person_name = input("Enter Person Name: ").strip()

if person_name == "":
    print("Invalid Name!")
    exit()

# -----------------------------
# Create Dataset Folder
# -----------------------------
dataset_path = os.path.join("dataset", person_name)
os.makedirs(dataset_path, exist_ok=True)

# -----------------------------
# Open Webcam
# -----------------------------
camera = cv2.VideoCapture(0)

count = 0
max_images = 20

print("\nLook at the camera...")
print("Capturing images...\n")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to access webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:

        # Draw Rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Crop Face
        face = gray[y:y+h, x:x+w]

        # Save Image
        filename = os.path.join(dataset_path, f"{count+1}.jpg")
        cv2.imwrite(filename, face)

        count += 1

        # Display Count
        cv2.putText(
            frame,
            f"Captured: {count}/{max_images}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        print(f"Saved Image {count}")

        # Small Delay
        cv2.waitKey(200)

        if count >= max_images:
            break

    cv2.imshow("Register Face", frame)

    # Quit if 20 images captured
    if count >= max_images:
        print("\nFace Registration Completed Successfully!")
        break

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()