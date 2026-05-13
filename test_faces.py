import face_recognition
import os
import cv2
import numpy as np

def test_load_faces():
    path = "detector/known_faces/"
    print(f"Checking path: {os.path.abspath(path)}")
    
    if not os.path.exists(path):
        print(f"ERROR: Path {path} does not exist!")
        return

    known_encodings = []
    known_names = []

    files = os.listdir(path)
    print(f"Found files: {files}")

    for filename in files:
        if filename.lower().endswith((".jpg", ".png")):
            full_path = os.path.join(path, filename)
            print(f"Processing {filename}...")
            
            try:
                img = face_recognition.load_image_file(full_path)
                encs = face_recognition.face_encodings(img)
                
                if len(encs) > 0:
                    print(f"  - Successfully encoded {filename} (Found {len(encs)} faces)")
                    known_encodings.append(encs[0])
                    known_names.append(filename)
                else:
                    print(f"  - WARNING: No face found in {filename}!")
            except Exception as e:
                print(f"  - ERROR processing {filename}: {e}")

    return known_encodings, known_names

if __name__ == "__main__":
    print("--- Starting Face Loading Test ---")
    test_load_faces()
    print("--- Test Complete ---")
