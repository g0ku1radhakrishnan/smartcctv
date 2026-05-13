
import os
import django
import sys
import time

# Setup Django
sys.path.append(os.getcwd())
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_cctv.settings')
django.setup()

from detector.camera import VideoCamera
from detector.models import Person, PersonPhoto

def run_diag():
    print("--- VideoCamera Diagnostic ---")
    cam = VideoCamera()
    print(f"Singleton Instance: {id(cam)}")
    print(f"Initialized flag: {cam.initialized}")
    print(f"Face App Loaded: {cam.face_app is not None}")
    
    # Wait for threads to start
    print("Waiting 3 seconds for camera threads...")
    time.sleep(3)
    
    print(f"Video Opened: {cam.video.isOpened() if cam.video else 'No'}")
    print(f"Latest High Res Frame: {cam.latest_frame_high is not None}")
    if cam.latest_frame_high is not None:
        print(f"Frame Shape: {cam.latest_frame_high.shape}")
    
    print(f"Known Encodings: {len(cam.known_face_encodings)}")
    print(f"Known Names: {len(cam.known_face_names)}")
    
    print("\n--- Database Diagnostic ---")
    persons = Person.objects.all()
    print(f"Total Persons in DB: {persons.count()}")
    for p in persons:
        print(f" - {p.name}: {p.photos.count()} photos")

if __name__ == "__main__":
    run_diag()
