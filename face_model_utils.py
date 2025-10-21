import os
import pickle
import cv2
from deepface import DeepFace
import numpy as np
from paths import FACE_MODEL_PKL, FACES_DIR

MODEL_PATH = FACE_MODEL_PKL
MODEL_NAME = "Facenet512"

#train face model function
def train_face_model():
    """Train DeepFace embeddings from user and criminal directories."""
    print("[INFO] Starting face model training...")

    # Ensure directories exist
    for folder in [FACES_DIR / "users", FACES_DIR / "criminals"]:
        folder.mkdir(parents=True, exist_ok=True)

    # Remove old model to avoid stale encodings
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()
        print(f"[INFO] Old model removed: {MODEL_PATH.name}")

    database = []

    # Loop through roles
    for role in ["users", "criminals"]:
        role_dir = FACES_DIR / role
        if not role_dir.exists():
            continue

        for person_name in os.listdir(role_dir):
            person_folder = role_dir / person_name
            if not person_folder.is_dir():
                continue

            for img_file in person_folder.iterdir():
                if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                    continue

                try:
                    rep_result = DeepFace.represent(
                        img_path=str(img_file),
                        model_name=MODEL_NAME,
                        enforce_detection=False
                    )

                    # Extract valid embeddings
                    if isinstance(rep_result, list) and len(rep_result) > 0 and "embedding" in rep_result[0]:
                        rep = np.array(rep_result[0]["embedding"], dtype=np.float32)
                        database.append({
                            "name": person_name,
                            "role": role[:-1],  # "user" or "criminal"
                            "embedding": rep
                        })
                        print(f"[{role.upper()}] Encoded: {person_name} → {img_file.name}")
                    else:
                        print(f"[WARN] No embedding found for {img_file.name}")

                except Exception as e:
                    print(f"[WARN] Failed to encode {img_file.name}: {e}")

    if not database:
        print("❌ No valid faces found. Model not saved.")
        return

    # Save embeddings to model file
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(database, f)

    print(f"✅ Model retrained successfully!")
    print(f"   Total identities: {len(set(d['name'] for d in database))}")
    print(f"   Total embeddings: {len(database)}")
    print(f"   Saved to: {MODEL_PATH}")

#load model function for use
def load_face_model():
    if not MODEL_PATH.exists():
        print("No model file found. Please train first.")
        return [], [], []

    with open(MODEL_PATH, "rb") as f:
        database = pickle.load(f)

    encs = [d["embedding"] for d in database]
    names = [d["name"] for d in database]
    roles = [d["role"] for d in database]

    print(f"[INFO] Loaded {len(encs)} embeddings from {MODEL_PATH}")
    return encs, names, roles


#main face recognition function
def recognize_faces(frame, encs, names, roles, threshold=0.55):
    results = []
    if frame is None:
        return results

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    if len(faces) == 0:
        return results

    for (x, y, w, h) in faces:
        face_crop = frame[y:y+h, x:x+w]

        try:
            rep_result = DeepFace.represent(
                img_path=face_crop,
                model_name=MODEL_NAME,
                enforce_detection=False
            )

            if not (isinstance(rep_result, list) and len(rep_result) > 0 and "embedding" in rep_result[0]):
                continue

            rep = np.array(rep_result[0]["embedding"], dtype=np.float32)

            # Compare with known embeddings (cosine distance)
            best_match = {"dist": float("inf"), "name": "Unknown", "role": "unknown"}
            for emb, name, role in zip(encs, names, roles):
                dist = DeepFace.findCosineDistance(rep, emb)
                if dist < best_match["dist"]:
                    best_match.update({"dist": dist, "name": name, "role": role})

            if best_match["dist"] < threshold:
                results.append((best_match["name"], best_match["role"], (x, y, x+w, y+h)))
            else:
                results.append(("Unknown", "unknown", (x, y, x+w, y+h)))

        except Exception as e:
            print(f"[WARN] Recognition error: {e}")
            continue

    return results
