import os
import csv
import shutil
import cv2
import requests
import threading
import tkinter as tk
from tkinter import Tk, Button, Label, filedialog, simpledialog, messagebox
from face_model_utils import MODEL_PATH
# === Project modules ===
from face_train import train_face_model
from process import run_detection
from paths import FACES_DIR, DB_DIR, BASE_DIR

# Where to store alert targets (Telegram chat IDs / Discord webhooks / optional token)
CONFIG_FILE = BASE_DIR / "alert_config.txt"

CSV_CRIMINALS = DB_DIR / "criminal_db.csv"
CSV_USERS = DB_DIR / "register.csv"

# Ensure required folders exist
(FACES_DIR / "criminals").mkdir(parents=True, exist_ok=True)
(FACES_DIR / "users").mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)

# ---------- helpers to load/save config ----------
def load_alert_config():
    chat_ids, webhooks, token = [], [], ""
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("CHAT_ID="):
                    chat_ids.append(line.split("=", 1)[1])
                elif line.startswith("DISCORD_WEBHOOK="):
                    webhooks.append(line.split("=", 1)[1])
                elif line.startswith("TELEGRAM_TOKEN="):
                    token = line.split("=", 1)[1]
    return chat_ids, webhooks, token

def save_alert_config(chat_ids, webhooks, token=""):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        for cid in chat_ids:
            f.write(f"CHAT_ID={cid}\n")
        for wh in webhooks:
            f.write(f"DISCORD_WEBHOOK={wh}\n")
        if token:
            f.write(f"TELEGRAM_TOKEN={token}\n")

# ---------- Alert Settings (Telegram & Discord) ----------
def open_alert_settings(root):
    """Popup window to edit Telegram Chat IDs / Discord Webhooks and test both."""
    settings_win = tk.Toplevel(root)
    settings_win.title("Alert Configuration")
    settings_win.geometry("540x430")
    settings_win.resizable(False, False)

    tk.Label(settings_win, text="📢 Configure Alerts", font=("Arial", 14, "bold")).pack(pady=10)

    # Telegram IDs
    tk.Label(settings_win, text="Telegram Chat IDs (comma-separated):", font=("Arial", 10)).pack(pady=(5, 2))
    tele_entry = tk.Entry(settings_win, width=68)
    tele_entry.pack(pady=3)

    # Discord Webhooks
    tk.Label(settings_win, text="Discord Webhook URLs (comma-separated):", font=("Arial", 10)).pack(pady=(10, 2))
    disc_entry = tk.Entry(settings_win, width=68)
    disc_entry.pack(pady=3)

    # Optional: Telegram Bot Token (saved so tests work without retyping)
    tk.Label(settings_win, text="Telegram Bot Token (optional, used for tests):", font=("Arial", 10)).pack(pady=(10, 2))
    token_entry = tk.Entry(settings_win, width=68, show="*")
    token_entry.pack(pady=3)

    # Load existing config if present
    chat_ids_cfg, webhooks_cfg, token_cfg = load_alert_config()
    if chat_ids_cfg:
        tele_entry.insert(0, ",".join(chat_ids_cfg))
    if webhooks_cfg:
        disc_entry.insert(0, ",".join(webhooks_cfg))
    if token_cfg:
        token_entry.insert(0, token_cfg)

    # Save settings to file
    def save_alert_settings():
        chat_ids = [cid.strip() for cid in tele_entry.get().split(",") if cid.strip()]
        webhooks = [wh.strip() for wh in disc_entry.get().split(",") if wh.strip()]
        token = token_entry.get().strip()
        save_alert_config(chat_ids, webhooks, token)
        messagebox.showinfo("Saved", "✅ Alert settings updated successfully!")

    # ---- TEST ALERT BUTTONS ----
    def send_test_discord():
        webhooks = [wh.strip() for wh in disc_entry.get().split(",") if wh.strip()]
        if not webhooks:
            messagebox.showwarning("Missing Webhook", "⚠️ Please enter at least one Discord webhook URL.")
            return

        def _send():
            ok = True
            for wh in webhooks:
                try:
                    r = requests.post(wh, data={"content": "✅ Test Alert: Discord connection successful!"}, timeout=10)
                    if r.status_code not in (200, 204):
                        ok = False
                        print(f"[Discord Test Failed] {r.status_code}: {r.text}")
                except Exception as e:
                    ok = False
                    print(f"[Discord Test Exception] {e}")
            messagebox.showinfo("Discord", "✅ Discord test alert sent!" if ok else "⚠️ Some Discord tests failed. Check console.")

        threading.Thread(target=_send, daemon=True).start()

    def send_test_telegram():
        chat_ids = [cid.strip() for cid in tele_entry.get().split(",") if cid.strip()]
        if not chat_ids:
            messagebox.showwarning("Missing Chat ID", "⚠️ Please enter at least one Telegram Chat ID.")
            return

        token = token_entry.get().strip()
        if not token:
            token = simpledialog.askstring("Telegram Bot Token", "Enter your Telegram Bot Token:")
            if not token:
                return

        def _send():
            ok = True
            for cid in chat_ids:
                try:
                    url = f"https://api.telegram.org/bot{token}/sendMessage"
                    r = requests.post(url, data={"chat_id": cid, "text": "✅ Test Alert: Telegram connection successful!"}, timeout=10)
                    if r.status_code != 200:
                        ok = False
                        print(f"[Telegram Test Failed] {r.status_code}: {r.text}")
                except Exception as e:
                    ok = False
                    print(f"[Telegram Test Exception] {e}")
            messagebox.showinfo("Telegram", "✅ Telegram test alert sent!" if ok else "⚠️ Some Telegram tests failed. Check console.")

        threading.Thread(target=_send, daemon=True).start()

    # Buttons
    tk.Button(settings_win, text="💾 Save Settings", command=save_alert_settings,
              bg="#0078D7", fg="white", width=20).pack(pady=10)

    test_frame = tk.Frame(settings_win)
    test_frame.pack(pady=5)
    tk.Button(test_frame, text="🔔 Test Discord", command=send_test_discord,
              bg="#5865F2", fg="white", width=18).grid(row=0, column=0, padx=10)
    tk.Button(test_frame, text="📱 Test Telegram", command=send_test_telegram,
              bg="#2AABEE", fg="white", width=18).grid(row=0, column=1, padx=10)

    tk.Button(settings_win, text="Close", command=settings_win.destroy, width=20).pack(pady=12)

# ---------- CSV Utilities ----------
def add_row_to_csv(csv_path, row, headers):
    """Append a new entry to CSV with headers if missing."""
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(row)

def remove_row_from_csv(csv_path, name):
    """Remove entry by name from CSV."""
    if not csv_path.exists():
        return
    rows, headers = [], None
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        for row in reader:
            if row and row[0] != name:
                rows.append(row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if headers:
            writer.writerow(headers)
        writer.writerows(rows)

# ---------- Register User (manual photo capture via SPACE) ----------
def register_user():
    name = simpledialog.askstring("Register User", "Enter user name:")
    if not name:
        return

    folder = FACES_DIR / "users" / name
    folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        messagebox.showerror("Error", "Camera not found.")
        return

    messagebox.showinfo(
        "Webcam",
        "Press SPACE to take a photo.\nPress ESC to finish registration."
    )

    cv2.namedWindow("Registering User", cv2.WINDOW_NORMAL)
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Registering User", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            count += 1
            path = folder / f"{count}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"[CAPTURED] {path.name}")
            cv2.putText(frame, f"Saved: {path.name}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Registering User", frame)
            cv2.waitKey(300)

    cap.release()
    cv2.destroyAllWindows()

    if count == 0:
        messagebox.showinfo("No Photos", "No photos were captured. User not registered.")
        return

    add_row_to_csv(CSV_USERS, [name, str(folder)], ["name", "folder_path"])

    # Retrain model in background to prevent freezing
    def retrain_async():
        try:
            train_face_model()
            messagebox.showinfo("Success", f"✅ User '{name}' registered and model updated!")
        except Exception as e:
            messagebox.showerror("Training Error", f"Model training failed:\n{e}")

    threading.Thread(target=retrain_async, daemon=True).start()


# ---------- Register Criminal ----------
def register_criminal():
    name = simpledialog.askstring("Register Criminal", "Enter criminal name:")
    if not name:
        return
    crime = simpledialog.askstring("Register Criminal", "Enter crime description:") or "Unknown"
    folder = FACES_DIR / "criminals" / name
    folder.mkdir(parents=True, exist_ok=True)

    img_paths = filedialog.askopenfilenames(
        title="Select Criminal Images",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not img_paths:
        return

    for img in img_paths:
        dest = folder / os.path.basename(img)
        shutil.copy(img, dest)

    add_row_to_csv(CSV_CRIMINALS, [name, str(folder), crime], ["name", "folder_path", "crime"])
    try:
        train_face_model()
        messagebox.showinfo("Success", f"✅ Criminal '{name}' registered and model updated!")
    except Exception as e:
        messagebox.showerror("Training Error", f"Model training failed:\n{e}")

# ---------- Delete User / Criminal ----------
def delete_user():
    name = simpledialog.askstring("Delete User", "Enter user name to delete:")
    if not name:
        return

    folder = FACES_DIR / "users" / name
    if folder.exists():
        shutil.rmtree(folder)
    remove_row_from_csv(CSV_USERS, name)

    # Remove old model to force rebuild
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()

    train_face_model()
    messagebox.showinfo("Deleted", f"🗑️ User '{name}' deleted and model retrained.")


def delete_criminal():
    name = simpledialog.askstring("Delete Criminal", "Enter criminal name to delete:")
    if not name:
        return

    folder = FACES_DIR / "criminals" / name
    if folder.exists():
        shutil.rmtree(folder)
    remove_row_from_csv(CSV_CRIMINALS, name)

    # Remove old model to force rebuild
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()

    train_face_model()
    messagebox.showinfo("Deleted", f"🗑️ Criminal '{name}' deleted and model retrained.")


# ---------- Start Program ----------
def start_program():
    try:
        run_detection()
    except Exception as e:
        messagebox.showerror("Error", f"Program failed:\n{e}")

# ---------- GUI ----------
root = Tk()
root.title("Criminal Detection System")
root.geometry("440x520")

Label(root, text="Criminal Detection System", font=("Arial", 16, "bold")).pack(pady=20)

Button(root, text="▶ Start Program", font=("Arial", 12), width=28, command=start_program).pack(pady=6)
Button(root, text="👤 Register User", font=("Arial", 12), width=28, command=register_user).pack(pady=6)
Button(root, text="🚨 Register Criminal", font=("Arial", 12), width=28, command=register_criminal).pack(pady=6)
Button(root, text="🗑️ Delete User", font=("Arial", 12), width=28, command=delete_user).pack(pady=6)
Button(root, text="🗑️ Delete Criminal", font=("Arial", 12), width=28, command=delete_criminal).pack(pady=6)
Button(root, text="⚙️ Configure Alerts (Discord & Telegram)", font=("Arial", 12), width=28,
       command=lambda: open_alert_settings(root)).pack(pady=14)

Label(root, text="Model auto-trains after each action", font=("Arial", 9, "italic")).pack(pady=6)
Label(root, text="Press 'Q' to exit recognition", font=("Arial", 9, "italic")).pack()

root.mainloop()
