import cv2
import os
import numpy as np
from ultralytics import YOLO
import threading
import time
import copy
import winsound  # Added for local CCTV speaker audio
from django.core.files.base import ContentFile
from .notifications import trigger_phone_call

class VideoCamera(object):
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(VideoCamera, cls).__new__(cls)
                    cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return
        self.initialized = True
        self.startup_time = time.time()
        
        # ---------------------------------------------------------
        # SETTINGS - OPTIMIZED FOR BACKGROUND SUBTRACTION + FACE RECOGNITION
        # ---------------------------------------------------------
        self.source = 0 # Webcam
        self.capture_width = 1280 
        self.capture_height = 720
        self.display_width = 640
        self.display_height = 480 
        
        # BACKGROUND SUBTRACTION SETTINGS
        self.use_motion_detection = True  # Set False to always detect
        self.motion_threshold = 2000  # Pixels needed to trigger
        self.motion_cooldown_frames = 90  # Keep detecting for N frames after motion stops
        self.motion_cooldown_counter = 0
        self.motion_detection_interval = 3  # Check motion every 3rd frame
        
        # FACE RECOGNITION SETTINGS
        # Process loop now runs at ~10 FPS (1/3rd of video). 
        # So interval of 3 means check face every 3rd processed frame => ~3 times/sec.
        self.face_detection_interval = 6
        self.min_face_size = 40
        self.face_match_tolerance = 0.60  # Cosine match tolerance (lower is stricter)
        self.enable_face_enhancement = True
        
        # DYNAMIC SYSTEM SETTINGS
        self.is_armed = True
        self.alerts_enabled = True
        self.sensitivity = 50 # 1-100 scale
        self.target_phone = None
        self.secondary_phone = None
        self.active_camera_id = None
        
        # PERSISTENCE SETTINGS (Keep showing known faces even when motion stops)
        self.persist_known_faces = True  # Keep showing recognized faces
        self.known_face_timeout = 120  # Frames to keep showing known face after motion stops
        
        # TIMER SETTINGS
        self.anonymous_timer = 5
        self.unknown_first_seen = 0.0
        self.unknown_last_seen = 0.0
        
        # ---------------------------------------------------------
        # STATE
        # ---------------------------------------------------------
        self.video = None 
        self.model = None 
        
        # Frames
        self.latest_frame_high = None
        self.latest_frame_display = None
        
        # AI Logic State
        self.stopped = False
        self.frame_count = 0
        self.detections = []
        self.system_status = ("Initializing...", (255, 255, 255))
        
        # Motion tracking
        self.last_motion_frame = 0
        self.motion_active = False
        
        # Thread Synchronization
        self.render_cond = threading.Condition() # For the browser stream
        self.process_cond = threading.Condition() # For the AI worker
        self.lock = threading.Lock() # Protect shared data (detections)
        
        # Client Management
        self.active_clients = 0
        self.monitoring_active = False

        # AI Resources
        self.known_face_encodings = []
        self.known_face_names = []
        self.fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False) # shadows=False is faster
        
        # Note: We do NOT start threads here anymore. They start when first client connects.

        # CLAHE for low light enhancement
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        
        # Detection persistence (keep showing faces even after motion stops)
        self.persistent_detections = {}  # {detection_id: (detection_data, last_seen_frame)}
        self.track_labels = {}  # Store known identities for track IDs
        self.detection_timeout = self.known_face_timeout

        # Alert State
        self.intruder_active = False
        self.last_log_time = 0  # To prevent DB spam
        
        # Low Light State
        self.night_mode = False
        self.gamma_table = None
        
        
        
        # INIT INSIGHTFACE (State-of-the-Art & CPU Friendly)
    
        try:
            from insightface.app import FaceAnalysis
            # 'buffalo_sc' is small, fast, and very accurate. We force CPU for safety.
            self.face_app = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider'])
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            print("[INFO] InsightFace Loaded Successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load InsightFace: {e}")
            self.face_app = None
        
        # Notification Control
        self.notifications_paused_until = 0

        # Start System
        threading.Thread(target=self.start_system, daemon=True).start()

    def get_system_status(self):
        with self.lock:
            # Modify color and text if disarmed
            text = self.system_status[0] if self.is_armed else "System Disarmed"
            color = self.system_status[1] if self.is_armed else (150, 150, 150)
            
            return {
                "intruder": self.intruder_active and self.is_armed,
                "text": text,
                "color": color, # Tuple (R, G, B)
                "notifications_paused": time.time() < self.notifications_paused_until,
                "pause_remaining": int(self.notifications_paused_until - time.time()) if time.time() < self.notifications_paused_until else 0,
                "is_armed": self.is_armed
            }

    def increment_clients(self):
        with self.lock:
            self.active_clients += 1
            print(f"[INFO] Client Connected. Active: {self.active_clients}")

    def decrement_clients(self):
        with self.lock:
            self.active_clients = max(0, self.active_clients - 1)
            print(f"[INFO] Client Disconnected. Active: {self.active_clients}")

    def get_uptime_hours(self):
        """Returns elapsed hour since system initialization."""
        if hasattr(self, 'startup_time'):
            hours = (time.time() - self.startup_time) / 3600.0
            # If less than an hour, show 1 to avoid '0h' early on
            return max(1, int(hours))
        return 0

    def update_settings(self, is_armed=None, sensitivity=None, target_phone=None, secondary_phone=None, alerts_enabled=None, active_camera=None, camera_id=None, anonymous_timer=None):
        """Update live settings from the database/dashboard"""
        with self.lock:
            if is_armed is not None:
                self.is_armed = is_armed
                if not is_armed:
                    self.intruder_active = False # Reset intruder state
            if alerts_enabled is not None:
                self.alerts_enabled = alerts_enabled
            if sensitivity is not None:
                self.sensitivity = sensitivity
            if target_phone is not None:
                self.target_phone = target_phone
            if secondary_phone is not None:
                self.secondary_phone = secondary_phone
            if camera_id is not None:
                self.active_camera_id = camera_id
            if anonymous_timer is not None:
                self.anonymous_timer = anonymous_timer
                
            if active_camera is not None and active_camera != self.source:
                self.source = active_camera
                print(f"[INFO] Switching Camera to source: {self.source}")
                self.switch_camera()
                
            print(f"[INFO] Settings Updated: Armed={self.is_armed}, Alerts={self.alerts_enabled}, Sensitivity={self.sensitivity}, Phone={self.target_phone}, Camera={self.source}, AnonTimer={self.anonymous_timer}s")

    def switch_camera(self):
        """Restarts the video capture with the new source."""
        if self.video and self.video.isOpened():
            self.video.release()
            
        print(f"[INFO] Opening New Camera Source: {self.source}...")
        self.video = cv2.VideoCapture(self.source)
        
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.video.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        if not self.video.isOpened():
             print(f"[ERROR] Could not open video source: {self.source}")

    def load_known_faces(self):
        """Load known faces from the database instead of just a folder"""
        print("[INFO] Loading known faces from database...")
        
        with self.lock:
            # CRITICAL: Clear existing data to prevent duplicates
            self.known_face_encodings = []
            self.known_face_names = []
        
        # We import here to ensure Django is ready
        from .models import Person, PersonPhoto
        
        loaded_count = 0
        persons = Person.objects.prefetch_related('photos').all()
        
        for person in persons:
            for photo in person.photos.all():
                try:
                    filepath = photo.image.path
                    if not os.path.exists(filepath):
                        continue
                        
                    img = cv2.imread(filepath)
                    if img is not None and hasattr(self, 'face_app') and self.face_app:
                        faces = self.face_app.get(img)
                        if faces:
                            with self.lock:
                                self.known_face_encodings.append(faces[0].normed_embedding)
                                self.known_face_names.append(person.name)
                            loaded_count += 1
                except Exception as e:
                    print(f"  ✗ Failed loading photo for {person.name}: {e}")
        
        print(f"[INFO] Loaded {loaded_count} face encodings for {persons.count()} persons")
        if loaded_count == 0:
            print("[WARNING] No known faces in database!")

    def enhance_image(self, image):
        """Enhance image quality for face recognition (CLAHE)"""
        if not self.enable_face_enhancement:
            return image
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def adjust_gamma(self, image, gamma=1.5):
        """Apply Gamma Correction for low light (Global brightness/contrast)"""
        # Build lookup table if not already cached for this gamma
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def increment_clients(self):
        with self.lock:
            self.active_clients += 1
            print(f"[INFO] New Client Connected (Total: {self.active_clients})")
            if self.active_clients == 1 and not self.monitoring_active:
                self.start_system()

    def decrement_clients(self):
        with self.lock:
            self.active_clients -= 1
            if self.active_clients < 0: self.active_clients = 0
            print(f"[INFO] Client Disconnected (Total: {self.active_clients})")
            
            if self.active_clients == 0 and self.monitoring_active:
                self.stop_system()

    def stop_system(self):
        print("[INFO] No active clients. Stopping Camera System...")
        self.stopped = True
        self.monitoring_active = False
        
        # Wake up threads so they can exit
        with self.render_cond: self.render_cond.notify_all()
        with self.process_cond: self.process_cond.notify_all()
        
        if self.video and self.video.isOpened():
            self.video.release()
            print("[INFO] Camera Resource Released.")

    def start_system(self):
        """Initializes heavy models and starts loops"""
        if self.monitoring_active: return
        
        self.stopped = False
        self.monitoring_active = True
        
        print("[INFO] Starting System...")
        
        # Load Model only if not loaded (optimization)
        if self.model is None:
            print("[INFO] Loading YOLO Model...")
            self.model = YOLO('yolov8s.pt') 
            self.load_known_faces()
            
            # Start sync with database settings when starting up
            try:
                # We do the import here, to ensure Django is ready before pulling models
                from .models import SystemSettings
                settings = SystemSettings.get_settings()
                
                cam_source = 0
                if settings.active_camera:
                    cam_source = int(settings.active_camera.source) if settings.active_camera.source.isdigit() else settings.active_camera.source
                    
                self.update_settings(
                    is_armed=settings.is_armed,
                    sensitivity=settings.sensitivity, 
                    target_phone=settings.primary_phone,
                    alerts_enabled=settings.alerts_enabled,
                    active_camera=cam_source,
                    camera_id=settings.active_camera.id if settings.active_camera else None,
                    anonymous_timer=settings.anonymous_timer
                )
            except Exception as e:
                print(f"[ERROR] Could not load SystemSettings from DB at startup: {e}")
        
        print("[INFO] Opening Camera...")
        self.video = cv2.VideoCapture(self.source)
        
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.video.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        if not self.video.isOpened():
             print(f"[ERROR] Could not open video source: {self.source}")
             self.stop_system()
             return
             
        print("[INFO] Video System Online")
        self.system_status = ("Active", (0, 255, 0))
        
        threading.Thread(target=self.capture_loop, daemon=True).start()
        threading.Thread(target=self.process_loop, daemon=True).start()

    def capture_loop(self):
        """Thread 1: Capture frames"""
        while not self.stopped:
            if not self.video.isOpened():
                time.sleep(1)
                continue
                
            ret, frame = self.video.read()
            if not ret:
                time.sleep(0.01) # Short sleep to prevent busy loop on error
                continue
            
            # Tiny sleep to release GIL and let other threads allow smooth streaming
            time.sleep(0.005)
            
            high_res = frame 
            display_frame = cv2.resize(frame, (self.display_width, self.display_height))
            
            # ----------------------------------------------------
            # AUTO LOW LIGHT ENHANCEMENT
            # ----------------------------------------------------
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            
            # Hysteresis to prevent flickering
            if self.night_mode:
                if brightness > 100:  # Brighter threshold to exit night mode
                    self.night_mode = False
                    print("[INFO] Exiting Night Mode")
            else:
                if brightness < 60:   # Darker threshold to enter night mode
                    self.night_mode = True
                    print(f"[INFO] Entering Night Mode (Brightness: {brightness:.1f})")
            
            if self.night_mode:
                # Apply Gamma Correction (Makes dark areas visible without washing out too much)
                gamma_val = 2.0 if brightness < 30 else 1.5
                display_frame = self.adjust_gamma(display_frame, gamma=gamma_val)
                # Apply to high res too for better recognition
                high_res = self.adjust_gamma(high_res, gamma=gamma_val)
                
                # Add indicator
                cv2.putText(display_frame, "NIGHT MODE", (10, 470), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            with self.lock:
                self.latest_frame_high = high_res
                self.latest_frame_display = display_frame
            
            with self.render_cond:
                self.render_cond.notify_all()
            
            # ----------------------------------------------------
            # THROTTLE AI PROCESSING (The Anti-Freeze Fix)
            # ----------------------------------------------------
            # Only notify AI thread every 3rd frame (drops AI to ~10 FPS)
            # This guarantees the capture loop stays fast for smooth video!
            if self.video.get(cv2.CAP_PROP_POS_FRAMES) % 3 == 0:
                with self.process_cond:
                    self.process_cond.notify()

    def pause_notifications(self, seconds=300): # Default 5 minutes
        with self.lock:
            self.notifications_paused_until = time.time() + seconds
            print(f"[INFO] Notifications paused for {seconds} seconds")
            
    def resume_notifications(self):
        with self.lock:
            self.notifications_paused_until = 0
            print("[INFO] Notifications manually resumed")

    def process_loop(self):
        """Thread 2: AI Processing with SMART motion detection"""
        while not self.stopped:
            
            with self.process_cond:
                self.process_cond.wait()
                with self.lock:
                    if self.latest_frame_high is None: 
                        continue
                    frame_high = self.latest_frame_high.copy()
                    frame_disp = self.latest_frame_display.copy()
            
            self.frame_count += 1
            
            # ----------------------------------------------------
            # SMART BACKGROUND SUBTRACTION
            # ----------------------------------------------------
            
            # Smart Motion: Downscale for 4x faster processing
            # Only check motion every Nth frame
            if self.frame_count % self.motion_detection_interval == 0:
                small_frame = cv2.resize(frame_disp, (320, 240))
                fgmask = self.fgbg.apply(small_frame)
                motion_pixels = np.count_nonzero(fgmask)
                
                # Adjust threshold for smaller resolution (scale down by 4)
                # Apply sensitivity scale: 1 (least sensitive) to 100 (most sensitive)
                dynamic_threshold = self.motion_threshold * (101 - max(1, min(100, self.sensitivity))) / 50.0
                
                motion_detected = motion_pixels > (dynamic_threshold / 4)
                
                if motion_detected:
                    self.last_motion_frame = self.frame_count
                    self.motion_active = True
                    self.motion_cooldown_counter = self.motion_cooldown_frames
            else:
                # Reuse previous motion state
                motion_detected = self.motion_active
            
            # COOLDOWN LOGIC: Keep processing for N frames after motion stops
            # This allows face recognition to continue even when person stops moving
            if self.motion_cooldown_counter > 0:
                self.motion_cooldown_counter -= 1
                should_process = True
            else:
                self.motion_active = False
                should_process = not self.use_motion_detection  # If motion detection disabled, always process
            
            # ----------------------------------------------------
            # DETECTION LOGIC
            # ----------------------------------------------------
            
            new_detections = []
            status_text = "Monitoring..."
            status_color = (0, 255, 0)
            
            if should_process:
                
                # Run YOLO detection & tracking
                if self.frame_count % self.face_detection_interval == 0:
                    
                    # Detect & Track people with lower confidence in general
                    results = self.model.track(frame_disp, classes=[0], persist=True, tracker="botsort.yaml", verbose=False, conf=0.45)
                    
                    found_human = False
                    current_detection_ids = set()
                    
                    if not hasattr(self, 'track_labels'):
                        self.track_labels = {}
                    
                    for r in results:
                        if r.boxes.id is None:
                            continue  # Skip if tracker didn't assign an ID
                            
                        track_ids = r.boxes.id.int().cpu().tolist()
                        boxes = r.boxes.xyxy.cpu().tolist()
                        
                        for track_id, box in zip(track_ids, boxes):
                            found_human = True
                            
                            # Get YOLO coordinates (display frame)
                            x1, y1, x2, y2 = map(int, box)
                            
                            # Check label persistence
                            known_data = self.track_labels.get(track_id)
                            if known_data:
                                label, color, confidence = known_data
                            else:
                                label = "Unknown"
                                color = (0, 0, 255)  # Red for unknown
                                confidence = 0.0
                            
                            # Only run expensive face recognition if they are Unknown
                            if label == "Unknown":
                                # ---------------------------------------
                                # FACE RECOGNITION ON HIGH RES
                                # ---------------------------------------
                                
                                # Scale to high res
                                h_high, w_high = frame_high.shape[:2]
                                h_disp, w_disp = frame_disp.shape[:2]
                                
                                scale_x = w_high / w_disp
                                scale_y = h_high / h_disp
                                
                                hx1 = int(x1 * scale_x)
                                hy1 = int(y1 * scale_y)
                                hx2 = int(x2 * scale_x)
                                hy2 = int(y2 * scale_y)
                                
                                # Add padding (25% top for head/hair, 20% sides/bottom)
                                width = hx2 - hx1
                                height = hy2 - hy1
                                pad_x = int(width * 0.20)
                                pad_top = int(height * 0.25)
                                pad_bottom = int(height * 0.20)
                                
                                hx1 = max(0, hx1 - pad_x)
                                hy1 = max(0, hy1 - pad_top)
                                hx2 = min(w_high, hx2 + pad_x)
                                hy2 = min(h_high, hy2 + pad_bottom)
                                
                                # Extract and process crop
                                if (hx2 - hx1) > self.min_face_size and (hy2 - hy1) > self.min_face_size:
                                    person_crop = frame_high[hy1:hy2, hx1:hx2]
                                    person_crop = self.enhance_image(person_crop)
                                    face_encs = []
                                    
                                    if hasattr(self, 'face_app') and self.face_app:
                                        try:
                                            # InsightFace uses BGR natively, so we just pass the crop
                                            faces = self.face_app.get(person_crop)
                                            if faces:
                                                # Using the largest/most prominent face detected
                                                face_encs = [faces[0].normed_embedding]
                                        except Exception as e:
                                            print(f"[ERROR] InsightFace Extraction Failed: {e}")
                                    
                                    if face_encs and len(self.known_face_encodings) > 0:
                                        # Find best match
                                        best_name = None
                                        best_distance = float('inf')
                                        
                                        for enc in face_encs:
                                            # Distance based on Cosine Similarity: distance = 1.0 - similarity
                                            distances = [1.0 - np.dot(enc, known) for known in self.known_face_encodings]
                                            
                                            if len(distances) > 0:
                                                min_idx = np.argmin(distances)
                                                min_dist = distances[min_idx]
                                                
                                                if min_dist < self.face_match_tolerance:
                                                    if min_dist < best_distance:
                                                        best_distance = min_dist
                                                        best_name = self.known_face_names[min_idx]
                                                        confidence = 1.0 - min_dist
                                            
                                            # Log the final decision
                                            if best_name:
                                                print(f"[RECOGNIZED] {best_name} (Dist: {best_distance:.4f})")
                                            else:
                                                if len(distances) > 0:
                                                     print(f"[UNKNOWN] Closest: {self.known_face_names[np.argmin(distances)]} (Dist: {np.min(distances):.4f})")
                                        
                                        if best_name:
                                            label = best_name
                                            color = (0, 255, 0)  # Green for known
                                            # Save identity to track label persistence dictionary
                                            self.track_labels[track_id] = (label, color, confidence)
                            
                            # Create detection entry using tracker ID
                            detection_id = str(track_id)
                            current_detection_ids.add(detection_id)
                            
                            display_label = label
                            if confidence > 0:
                                display_label = f"{label} ({confidence:.0%})"
                            
                            detection_data = {
                                'label': display_label,
                                'box': (x1, y1, x2, y2),
                                'color': color,
                                'is_known': color == (0, 255, 0)
                            }
                            
                            new_detections.append(detection_data)
                            
                            # PERSISTENCE: Store known faces to show even after motion stops
                            if self.persist_known_faces and color == (0, 255, 0):
                                self.persistent_detections[detection_id] = (detection_data, self.frame_count)
                    
                    # Clean up old persistent detections
                    expired_ids = [
                        det_id for det_id, (_, last_frame) in self.persistent_detections.items()
                        if self.frame_count - last_frame > self.detection_timeout
                    ]
                    for det_id in expired_ids:
                        del self.persistent_detections[det_id]
                    
                    # Update status
                    if found_human:
                        known_count = sum(1 for d in new_detections if d['is_known'])
                        unknown_count = len(new_detections) - known_count
                        
                        if unknown_count > 0:
                            current_time = time.time()
                            
                            # If it has been more than 2 seconds since we last saw an unknown person, reset the first_seen timer
                            if current_time - self.unknown_last_seen > 2.0:
                                self.unknown_first_seen = current_time
                                
                            self.unknown_last_seen = current_time
                            elapsed = current_time - self.unknown_first_seen
                            
                            if elapsed >= self.anonymous_timer:
                                status_text = f"⚠️ INTRUDER ({unknown_count})"
                                status_color = (0, 0, 255)
                                self.intruder_active = True
                                
                                # LOG TO DATABASE (Max 1 log per 10 seconds)
                                from .models import IntrusionLog
                                if current_time - self.last_log_time > 10:
                                    self.last_log_time = current_time
                                    try:
                                        # Create image file from frame
                                        ret, jpeg = cv2.imencode('.jpg', frame_high)
                                        if ret:
                                            img_content = ContentFile(jpeg.tobytes())
                                            img_name = f"intruder_{int(current_time)}.jpg"
                                            
                                            log = IntrusionLog.objects.create(
                                                details=f"Unknown person(s) detected: {unknown_count}",
                                                camera_id=self.active_camera_id
                                            )
                                            log.image.save(img_name, img_content, save=True)
                                            print(f"[INFO] Saved IntrusionLog ID: {log.id}")
                                    except Exception as e:
                                        print(f"[ERROR] Failed to save IntrusionLog: {e}")
                                
                                # Check if notifications are paused AND system is armed
                                if self.is_armed and self.alerts_enabled and time.time() > self.notifications_paused_until:
                                    # 1. Trigger phone call alert (non-blocking)
                                    phones_to_call = []
                                    if self.target_phone:
                                        phones_to_call.append(self.target_phone)
                                    if getattr(self, 'secondary_phone', None):
                                        phones_to_call.append(self.secondary_phone)
                                        
                                    if phones_to_call:
                                        threading.Thread(target=trigger_phone_call, args=(phones_to_call,), daemon=True).start()
    
                                    # 2. Trigger Local CCTV Speaker Alarm (non-blocking)
                                    if not hasattr(self, '_alarm_thread') or not self._alarm_thread or not self._alarm_thread.is_alive():
                                        self._alarm_thread = threading.Thread(target=self.play_device_alarm, daemon=True)
                                        self._alarm_thread.start()
                                elif not self.is_armed:
                                    print("[INFO] Alert suppressed (System Disarmed)")
                                elif not self.alerts_enabled:
                                    print("[INFO] Alert suppressed (Notifications Disabled)")
                                else:
                                    print(f"[INFO] Alert suppressed (Paused for {int(self.notifications_paused_until - time.time())}s)")
                            else:
                                # Not yet an intruder, just verifying
                                remaining = self.anonymous_timer - elapsed
                                status_text = f"⚠️ Unknown (Verifying... {max(1, int(remaining))}s)"
                                status_color = (0, 165, 255) # Orange
                                self.intruder_active = False
                        else:
                            status_text = f"Known Person ({known_count})"
                            status_color = (0, 255, 0)
                            self.intruder_active = False
                    elif motion_detected:
                        status_text = "Motion Detected..."
                        status_color = (0, 255, 255)
                        self.intruder_active = False
                    
                    with self.lock:
                        self.detections = new_detections
                        self.system_status = (status_text, status_color)
            
            else:
                # NO MOTION: Show persistent known faces if enabled
                if self.persist_known_faces and len(self.persistent_detections) > 0:
                    persistent_list = [
                        data for data, last_frame in self.persistent_detections.values()
                        if self.frame_count - last_frame < self.detection_timeout
                    ]
                    
                    if persistent_list:
                        with self.lock:
                            self.detections = persistent_list
                            self.system_status = (f"Known Person (Stationary)", (0, 255, 0))
                else:
                    # Clear detections when no motion
                    if self.frame_count % 30 == 0:
                        with self.lock:
                            self.detections = []
                            self.system_status = ("Monitoring...", (0, 255, 0))
                            self.intruder_active = False

    def get_frame(self):
        """Get rendered frame for display"""
        # If system is stopped/stopping, return None immediately
        if self.stopped: return None

        with self.render_cond:
            self.render_cond.wait()
            
            # Re-check after wake up
            if self.stopped: return None

            with self.lock:
                if self.latest_frame_display is None:
                    return self.get_blank_frame()
                
                frame = self.latest_frame_display.copy()
                current_detections = copy.deepcopy(self.detections)
                status_text, status_color = self.system_status

        # Draw UI
        for d in current_detections:
            x1, y1, x2, y2 = d['box']
            label = d['label']
            color = d['color']
            
            thickness = 3 if d['is_known'] else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Label
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Status bar
        cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (10, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # Info
        info_text = f"Motion: {'Yes' if self.motion_active else 'No'} | Known: {len(self.known_face_names)}"
        cv2.putText(frame, info_text, (400, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return jpeg.tobytes()

    def get_blank_frame(self):
        blank = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(blank, "Initializing...", (50, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        _, jpeg = cv2.imencode('.jpg', blank)
        return jpeg.tobytes()

    def play_device_alarm(self):
        """Plays a loud beep on the local CCTV computer speakers"""
        try:
            # Frequency: 2000Hz, Duration: 1000ms
            winsound.Beep(2000, 1000)
        except Exception as e:
            print(f"[ERROR] Could not play local sound: {e}")

    def __del__(self):
        self.stopped = True
        if self.video and self.video.isOpened():
            self.video.release()
            print("[INFO] Camera Resource Released.")
