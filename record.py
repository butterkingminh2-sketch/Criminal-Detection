import cv2
import time
from collections import deque
import threading
import csv
from paths import LOG_DIR, ALERTS_DIR

VIDEO_DIR = ALERTS_DIR / "recordings"
LOG_FILE = LOG_DIR / "detections.csv"

#log detections (this does take up space, could be removed by redefining the function)
def record_event(name: str, role: str, frame=None, threat_level=None):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    role_label = role.upper() if role else "UNKNOWN"
    name_label = name if name else "Unknown"

    #log it to csv
    file_exists = LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "name", "role", "threat"])
        writer.writerow([timestamp, name_label, role_label, threat_level or "N/A"])

    #log image
    if frame is not None:
        safe_name = name_label.replace(" ", "_")
        filename = f"{timestamp.replace(':', '-')}_{safe_name}.jpg"
        cv2.imwrite(str(VIDEO_DIR / filename), frame)

    print(f"[LOG] {timestamp} | {role_label}: {name_label} | Threat: {threat_level or 'N/A'} logged.")
class VideoRecorder:
    def __init__(self, buffer_seconds=10, fps=30):
        self.buffer = deque(maxlen=buffer_seconds * fps)
        self.recording = False
        self.fps = fps
        self.lock = threading.Lock()

    #buffer fix
    def update(self, frame):
        with self.lock:
            self.buffer.append(frame.copy())

    #saves clips (10s rewind + 20s record)
    def save_clip(self, filename, post_seconds=20, on_complete=None):
        if self.recording:
            print("[INFO] Already recording, skipping duplicate save.")
            return
        self.recording = True
        thread = threading.Thread(target=self._save_thread, args=(filename, post_seconds, on_complete))
        thread.start()

    #saving videos
    def _save_thread(self, filename, post_seconds, on_complete):
        print(f"[INFO] Saving clip to {filename}...")
        with self.lock:
            buffered_frames = list(self.buffer)
        if not buffered_frames:
            print("[WARN] No frames in buffer to save.")
            self.recording = False
            return
        height, width = buffered_frames[0].shape[:2]
        out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (width, height))
        for f in buffered_frames:
            out.write(f)
        start_time = time.time()
        while time.time() - start_time < post_seconds:
            with self.lock:
                if self.buffer:
                    out.write(self.buffer[-1])
            time.sleep(1 / self.fps)
        out.release()
        print(f"[INFO] Clip saved: {filename}")
        self.recording = False
        if on_complete:
            on_complete(filename)
