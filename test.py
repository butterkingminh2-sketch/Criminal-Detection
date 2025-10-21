import requests
import threading
import queue
import os
import json
from paths import CONFIG_FILE

BOT_TOKEN = "8476827955:AAGI18kpGCCEZKgetGjCJAY88NRaTSu2SPg"
API_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"
CHAT_IDS = []
DISCORD_WEBHOOKS = []

if CONFIG_FILE.exists():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("CHAT_ID="):
                CHAT_IDS.append(line.split("=", 1)[1])
            elif line.startswith("DISCORD_WEBHOOK="):
                DISCORD_WEBHOOKS.append(line.split("=", 1)[1])


alert_queue = queue.Queue()

#telegram functions: sends text to alert, sends photo proof and video proof
def _send_text(message: str):
    for chat_id in CHAT_IDS:
        try:
            r = requests.post(f"{API_URL}/sendMessage", json={"chat_id": chat_id, "text": message}, timeout=10)
            if r.status_code != 200:
                print(f"[Telegram WARN] Failed ({r.status_code}): {r.text}")
        except Exception as e:
            print(f"[Telegram ERROR] {e}")

def _send_photo(filepath, caption=None):
    for chat_id in CHAT_IDS:
        try:
            with open(filepath, "rb") as f:
                data = {"chat_id": chat_id, "caption": caption or ""}
                files = {"photo": f}
                r = requests.post(f"{API_URL}/sendPhoto", data=data, files=files, timeout=20)
                if r.status_code != 200:
                    print(f"[Telegram WARN] Photo failed ({r.status_code}): {r.text}")
        except Exception as e:
            print(f"[Telegram ERROR] {e}")

def _send_video(video_path: str, caption: str = ""):
    for chat_id in CHAT_IDS:
        try:
            with open(video_path, "rb") as video:
                files = {"video": video}
                data = {"chat_id": chat_id, "caption": caption}
                r = requests.post(f"{API_URL}/sendVideo", data=data, files=files, timeout=60)
                if r.status_code != 200:
                    print(f"[Telegram WARN] Video failed ({r.status_code}): {r.text}")
        except Exception as e:
            print(f"[Telegram ERROR] {e}")

#similar with telegram, except we send json payloads (changed since jan 2025)
def _send_discord(message, image_path=None, video_path=None):
    for webhook in DISCORD_WEBHOOKS:
        try:
            file_to_send = video_path or image_path
            has_file = file_to_send and os.path.exists(file_to_send)

            if has_file:
                filename = os.path.basename(file_to_send)
                mime_type = "video/mp4" if filename.lower().endswith(".mp4") else "image/jpeg"
                with open(file_to_send, "rb") as f:
                    response = requests.post(
                        webhook,
                        data={"payload_json": json.dumps({"content": message})},
                        files={"file": (filename, f, mime_type)},
                        timeout=60
                    )
            else:
                response = requests.post(webhook, json={"content": message}, timeout=10)

            if response.status_code not in (200, 204):
                print(f"[Discord WARN] Failed ({response.status_code}): {response.text}")
            else:
                print(f"[Discord]Sent {'file' if has_file else 'text'} successfully.")

        except Exception as e:
            print(f"[Discord ERROR] {e}")

#check task type and sends it without interruption
def alert_worker():
    while True:
        try:
            task = alert_queue.get()
            if task is None:
                break

            kind, payload = task

            if kind == "text":
                _send_text(payload)

            elif kind == "photo":
                _send_photo(payload["filepath"], payload.get("caption", ""))

            elif kind == "video":
                _send_video(payload["video_path"], payload.get("caption", ""))

            elif kind == "discord":
                _send_discord(payload["message"], payload.get("image_path"), payload.get("video_path"))

            print("Sent successfully.")

        except Exception as e:
            print(f"[ALERT ERROR] {e}")
        finally:
            alert_queue.task_done()

#start worker thread
threading.Thread(target=alert_worker, daemon=True).start()

# ========== PUBLIC FUNCTIONS ==========
def send_text(message: str):
    alert_queue.put(("text", message))

def send_photo(filepath, caption=None):
    alert_queue.put(("photo", {"filepath": filepath, "caption": caption}))

def send_video(video_path: str, caption: str = ""):
    alert_queue.put(("video", {"video_path": video_path, "caption": caption}))

def send_discord_alert(message, image_path=None, video_path=None):
    alert_queue.put(("discord", {"message": message, "image_path": image_path, "video_path": video_path}))
