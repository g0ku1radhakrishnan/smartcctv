import cv2
import face_recognition
import os
import numpy as np

def test_live_recognition():
    print("--- Loading Known Faces ---")
    known_face_encodings = []
    known_face_names = []
    
    path = "detector/known_faces/"
    for filename in os.listdir(path):
        if filename.lower().endswith((".jpg", ".png")):
            img = face_recognition.load_image_file(f"{path}{filename}")
            encs = face_recognition.face_encodings(img)
            if encs:
                known_face_encodings.append(encs[0])
                known_face_names.append(filename)
                print(f"Loaded {filename}")

    print("--- Opening Camera ---")
    video = cv2.VideoCapture(0)
    
    if not video.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Capturing 10 frames to let auto-exposure settle...")
    for _ in range(10):
        ret, frame = video.read()
    
    if not ret:
        print("ERROR: Could not read frame.")
        return

    print("Capturing Test Frame...")
    ret, frame = video.read()
    video.release()

    cv2.imwrite("debug_frame.jpg", frame)
    print("Saved debug_frame.jpg")
    
    # Resize like in the app
    # small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    # rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Try full size
    rgb_small_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    print("Detecting Faces...")
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    print(f"Found {len(face_locations)} faces.")

    for face_encoding in face_encodings:
        # Calculate distances
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances) if len(face_distances) > 0 else None
        
        if best_match_index is not None:
             distance = face_distances[best_match_index]
             name = known_face_names[best_match_index]
             print(f"Match Attempt: Closest is '{name}' with distance {distance:.4f}")
             
             if distance < 0.6:
                 print(f"SUCCESS: Identified as {name}")
             else:
                 print(f"FAILURE: Distance {distance:.4f} is too high (Threshold 0.6). Treated as Intruder.")
        else:
            print("No known faces to compare against.")

if __name__ == "__main__":
    test_live_recognition()
