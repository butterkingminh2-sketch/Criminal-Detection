import cv2
import time
import queue
import threading
from ultralytics import YOLO
from utils_model import recognize_faces_deepface, detect_weapon, get_location, analyze_threat
from face_model_utils import load_face_model
from record import VideoRecorder
from test import send_text, send_video, send_photo, send_discord_alert
from config import get_best_device
from paths import ALERTS_DIR


def run_detection():
    device = get_best_device()
    print("[INFO] Initializing system...")

    # Load models and embeddings
    encs, names, roles = load_face_model()
    person_model = YOLO("yolov8n.pt").to(device)
    recorder = VideoRecorder(buffer_seconds=10, fps=20)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Camera not found!")
        return

    print("[INFO] System running... Press 'q' to quit.")

    loc = get_location()
    last_alert_time = {}
    recent_recognitions = {}  # {name: last_seen_timestamp}
    RECOGNITION_HOLD = 3  # seconds to keep identity sticky

    ALERT_COOLDOWN = 15  # seconds

    seen_criminals = {}

    # Async DeepFace setup
    face_queue = queue.Queue(maxsize=2)
    result_queue = queue.Queue()

    def deepface_worker():
        while True:
            item = face_queue.get()
            if item is None:
                break
            crop, db = item
            try:
                result = recognize_faces_deepface(crop, db)
                result_queue.put(result)
            except Exception:
                pass
            finally:
                face_queue.task_done()

    threading.Thread(target=deepface_worker, daemon=True).start()
    database = [{"embedding": e, "name": n, "role": r} for e, n, r in zip(encs, names, roles)]

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Empty frame.")
            continue

        recorder.update(frame)
        small_frame = cv2.resize(frame, (640, 360))
        results = person_model.predict(small_frame, conf=0.45, verbose=False)
        if not results:
            continue

        scale_x = frame.shape[1] / 640
        scale_y = frame.shape[0] / 360

        detections = results[0].boxes
        for box in detections:
            if int(box.cls[0]) != 0:  # Only persons
                continue

            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = map(int, [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
            crop = frame[y1:y2, x1:x2]

            # Enqueue for DeepFace
            if not face_queue.full():
                face_queue.put((crop, database))

            # Detect weapons
            weapons = detect_weapon(crop)
            results_face = None
            if not result_queue.empty():
                results_face = result_queue.get()

            # === STABLE FACE RECOGNITION (reduces flickering) ===
            person_name, person_role = "Unknown", "unknown"
            if results_face:
                person_name, person_role, _ = results_face[0]

            # If recognized person → update memory
            now = time.time()
            if person_name != "Unknown":
                recent_recognitions[person_name] = now
            else:
                # Try to recall the last known identity if seen recently
                for name, last_seen in list(recent_recognitions.items()):
                    if now - last_seen < RECOGNITION_HOLD:
                        person_name = name
                        # Reassign correct role
                        for e, n, r in zip(encs, names, roles):
                            if n == name:
                                person_role = r
                                break
                        break

            # Draw bounding box
            color = (0, 255, 0) if person_role == "user" else (0, 0, 255) if person_role == "criminal" else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{person_name} ({person_role})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Skip if within cooldown
            now = time.time()
            if person_name in last_alert_time and now - last_alert_time[person_name] < ALERT_COOLDOWN:
                continue

            # === CRIMINAL DETECTED ===
            if person_role == "criminal" and person_name not in seen_criminals:
                seen_criminals[person_name] = {"armed": False}

                # Save snapshot
                face_crop = frame[max(0, y1 - 40):min(frame.shape[0], y2 + 40),
                                  max(0, x1 - 40):min(frame.shape[1], x2 + 40)]
                photo_path = ALERTS_DIR / f"{person_name}_{int(time.time())}.jpg"
                cv2.imwrite(str(photo_path), face_crop)

                alert_msg = (
                    f"🚨 CRIMINAL DETECTED!\n"
                    f"👤 Name: {person_name}\n"
                    f"📍 Location: {loc['address']}\n"
                    f"🕒 Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                print(alert_msg)
                send_text(alert_msg)
                send_photo(photo_path, caption=f"📸 Criminal Detected: {person_name}")
                send_discord_alert(alert_msg, image_path=photo_path)

                last_alert_time[person_name] = now

            # === CRIMINAL NOW ARMED ===
            elif person_role == "criminal" and weapons and not seen_criminals.get(person_name, {}).get("armed", False):
                seen_criminals[person_name]["armed"] = True

                alert_msg = (
                    f"🚨 ESCALATION DETECTED — CRIMINAL NOW ARMED!\n"
                    f"👤 {person_name}\n"
                    f"🔫 {', '.join(weapons)}\n"
                    f"📍 {loc['address']}\n"
                    f"🕒 {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                print(alert_msg)
                send_text(alert_msg)
                send_discord_alert(alert_msg)

                # Record video
                video_path = ALERTS_DIR / f"{person_name}_{int(time.time())}_armed.mp4"
                recorder.save_clip(video_path, post_seconds=15,
                                   on_complete=lambda f: send_video(f, caption=f"🎥 {person_name} now armed"))
                send_discord_alert(f"🎥 {person_name} now armed", video_path=video_path)

                last_alert_time[person_name] = now

            # === USER WITH WEAPON ===
            elif person_role == "user" and weapons:
                alert_msg = (
                    f"⚠️ REGISTERED USER WITH WEAPON DETECTED!\n"
                    f"👤 {person_name}\n"
                    f"🔫 {', '.join(weapons)}\n"
                    f"📍 {loc['address']}\n"
                    f"🕒 {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                print(alert_msg)

                # Snapshot
                face_crop = frame[max(0, y1 - 40):min(frame.shape[0], y2 + 40),
                                  max(0, x1 - 40):min(frame.shape[1], x2 + 40)]
                photo_path = ALERTS_DIR / f"{person_name}_{int(time.time())}.jpg"
                cv2.imwrite(str(photo_path), face_crop)
                send_text(alert_msg)
                send_photo(photo_path, caption="📸 Registered user with weapon")
                send_discord_alert(alert_msg, image_path=photo_path)

                last_alert_time[person_name] = now

            # === UNKNOWN WITH WEAPON ===
            elif person_role == "unknown" and weapons:
                alert_msg = (
                    f"🚨 ARMED UNKNOWN INDIVIDUAL DETECTED!\n"
                    f"🔫 {', '.join(weapons)}\n"
                    f"📍 {loc['address']}\n"
                    f"🕒 {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                print(alert_msg)

                # Snapshot
                face_crop = frame[max(0, y1 - 40):min(frame.shape[0], y2 + 40),
                                  max(0, x1 - 40):min(frame.shape[1], x2 + 40)]
                photo_path = ALERTS_DIR / f"Unknown_{int(time.time())}.jpg"
                cv2.imwrite(str(photo_path), face_crop)

                send_text(alert_msg)
                send_photo(photo_path, caption="📸 Armed unknown individual")
                send_discord_alert(alert_msg, image_path=photo_path)

                # Record video
                video_path = ALERTS_DIR / f"Unknown_{int(time.time())}.mp4"
                recorder.save_clip(video_path, post_seconds=15,
                                   on_complete=lambda f: send_video(f, caption="🎥 Armed unknown individual"))
                send_discord_alert("🎥 Armed unknown individual", video_path=video_path)

                last_alert_time[person_name] = now

        cv2.imshow("Surveillance Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_queue.put(None)
    print("[INFO] Program exited.")
