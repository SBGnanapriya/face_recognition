import cv2
import face_recognition
import pickle
import pyttsx3
import time
import threading
import os
import subprocess

with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

engine = pyttsx3.init()
engine.setProperty("rate", 150)

def speak(text):
    engine.say(text)
    engine.runAndWait()

video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not video.isOpened():
    print("❌ Camera not accessible")
    exit()

print("🎥 Camera started. Press 'q' to quit.")

spoken_time = {}            
last_seen = {}              
unknown_start_time = None   

COOLDOWN = 10            
REAPPEAR_TIME = 3           
UNKNOWN_THRESHOLD = 5      

# ================= ADD PERSON FUNCTION =================
def add_person(frame, box):
    name = input("📝 Enter name for this person: ").strip()
    if name == "":
        print("❌ Name cannot be empty")
        return

    person_dir = os.path.join("dataset", name)
    os.makedirs(person_dir, exist_ok=True)

    top, right, bottom, left = box
    face_img = frame[top:bottom, left:right]

    img_path = os.path.join(person_dir, f"{int(time.time())}.jpg")
    cv2.imwrite(img_path, face_img)

    print(f"✅ Image saved for {name}")
    print("🔄 Updating encodings...")

    # Re-run encoding script
    subprocess.run(["python", "encode_faces.py"])

    print("✅ Database updated. Restart program to recognize new face.")

# ================= MAIN LOOP =================
while True:
    ret, frame = video.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, locations)

    current_time = time.time()
    detected_names = set()

    for encoding, (top, right, bottom, left) in zip(encodings, locations):

        name = "Unknown person"
        matches = face_recognition.compare_faces(
            data["encodings"], encoding, tolerance=0.45
        )

        if True in matches:
            matched_idxs = [i for i, m in enumerate(matches) if m]
            counts = {}
            for i in matched_idxs:
                counts[data["names"][i]] = counts.get(data["names"][i], 0) + 1
            name = max(counts, key=counts.get)

        detected_names.add(name)

        # ================= DRAW =================
        color = (0, 255, 0) if name != "Unknown person" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # ================= SPEAK LOGIC =================
        last_spoken = spoken_time.get(name, 0)
        last_seen_time = last_seen.get(name, 0)

        speak_now = False

        if current_time - last_spoken >= COOLDOWN:
            speak_now = True

        if last_seen_time != 0 and current_time - last_seen_time >= REAPPEAR_TIME:
            speak_now = True

        if speak_now:
            spoken_time[name] = current_time
            threading.Thread(target=speak, args=(name,), daemon=True).start()

        last_seen[name] = current_time

        # ================= UNKNOWN HANDLING =================
        if name == "Unknown person":
            if unknown_start_time is None:
                unknown_start_time = current_time

            elif current_time - unknown_start_time >= UNKNOWN_THRESHOLD:
                threading.Thread(
                    target=speak,
                    args=("Can I add this person to database?",),
                    daemon=True
                ).start()

                choice = input("➕ Add this person to database? (y/n): ").lower()
                if choice == "y":
                    add_person(frame, (top, right, bottom, left))

                unknown_start_time = None
        else:
            unknown_start_time = None

    # ================= CLEAR DISAPPEARED =================
    for name in list(last_seen.keys()):
        if name not in detected_names:
            if current_time - last_seen[name] > REAPPEAR_TIME:
                last_seen[name] = 0

    cv2.imshow("Face Recognition with Voice", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ================= CLEANUP =================
video.release()
cv2.destroyAllWindows()
