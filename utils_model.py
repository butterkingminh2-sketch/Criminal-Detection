import requests
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
from paths import YOLO_WEAPON_MODEL

#importing model
weapon_mod = YOLO(str(YOLO_WEAPON_MODEL))

#define distance (for deepface)
def cosine_distance(a, b):
    a, b = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)

#main face recog function (model names check GitHub)
def recognize_faces_deepface(frame, database, model_name="Facenet512", threshold=0.55):
    results = []
    if frame is None or not isinstance(frame, np.ndarray):
        return results
    try:
        rep_result = DeepFace.represent(
            img_path=frame,
            model_name=model_name,
            enforce_detection=False)
        if not (isinstance(rep_result, list) and len(rep_result) > 0 and "embedding" in rep_result[0]):
            return results
        rep = np.array(rep_result[0]["embedding"], dtype=np.float32)
        best = {"dist": 9999, "name": "Unknown", "role": "unknown"}
        for entry in database:
            dist = cosine_distance(rep, entry["embedding"])
            if dist < best["dist"]:
                best.update({"dist": dist, "name": entry["name"], "role": entry["role"]})
        if best["dist"] < threshold:
            results.append((best["name"], best["role"], best["dist"]))
        else:
            results.append(("Unknown", "unknown", best["dist"]))
    except Exception as e:
        print(f"[WARN] DeepFace recognition error: {e}")
    return results

#yolo weapon detect function
def detect_weapon(frame, conf=0.4):
    detections = []
    try:
        results = weapon_mod.predict(frame, conf=conf, verbose=False)
        for box in results[0].boxes:
            cls = weapon_mod.names[int(box.cls)]
            if cls.lower() in ["knife", "gun", "bat", "weapon"]:
                detections.append(cls)
    except Exception as e:
        print(f"[WARN] Weapon detection failed: {e}")
    return detections

#pings approximate location using ipapi
def get_location():
    try:
        response = requests.get("https://ipapi.co/json/", timeout=5)
        data = response.json()
        return {
            "latitude": data.get("latitude"),
            "longitude": data.get("longitude"),
            "address": f"{data.get('city')}, {data.get('region')}, {data.get('country_name')}"
        }
    except Exception as e:
        print(f"[ERROR] Location lookup failed: {e}")
        return {"latitude": None, "longitude": None, "address": "Unknown"}

#assign simple threat thresholds
def analyze_threat(person_role, weapons):
    if person_role == "criminal" and weapons:
        return "High"
    elif person_role == "criminal":
        return "Medium"
    elif weapons:
        return "Medium"
    else:
        return "Low"
