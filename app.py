import cv2
import numpy as np
import pandas as pd
import os
from datetime import datetime
import tkinter as tk
from tkinter import messagebox

# Paths
MODEL_PATH = "trained_model/face_model.yml"
DATASET_PATH = "dataset/"
ATTENDANCE_FILE = "attendance.csv"

# Load trained recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

# Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Extract student info from filenames
def get_student_dict():
    students = {}
    for file in os.listdir(DATASET_PATH):
        if file.endswith(".jpg"):
            parts = file.split("_")
            name, sid = parts[0], int(parts[1])
            students[sid] = name
    return students

students_dict = get_student_dict()

# Mark attendance in CSV
def mark_attendance(student_id):
    student_name = students_dict.get(student_id, "Unknown")
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    # If file doesn't exist OR is empty → create with headers
    if not os.path.exists(ATTENDANCE_FILE) or os.stat(ATTENDANCE_FILE).st_size == 0:
        df = pd.DataFrame(columns=["ID", "Name", "Date", "Time"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    # Read the file
    df = pd.read_csv(ATTENDANCE_FILE)

    # Prevent duplicate entries (same student on same date)
    if not ((df["ID"] == student_id) & (df["Date"] == date_str)).any():
        new_data = pd.DataFrame([[student_id, student_name, date_str, time_str]],
                                columns=["ID", "Name", "Date", "Time"])
        df = pd.concat([df, new_data], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"✅ Attendance marked for {student_name} at {time_str}")
    else:
        print(f"⚠️ {student_name} already marked for today.")

# Start Attendance Function
def start_attendance():
    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])

            if conf < 70:  # Confidence threshold
                name = students_dict.get(id_, "Unknown")
                mark_attendance(id_)
                cv2.putText(frame, name, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            else:
                cv2.putText(frame, "Unknown", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        cv2.imshow("Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

# Export today's attendance
def export_attendance():
    export_folder = "attendence_data"
    if not os.path.exists(ATTENDANCE_FILE) or os.stat(ATTENDANCE_FILE).st_size == 0:
        messagebox.showwarning("Export Failed", "No attendance data available.")
        return

    df = pd.read_csv(ATTENDANCE_FILE)
    today = datetime.now().strftime("%Y-%m-%d")

    today_df = df[df["Date"] == today]
    if today_df.empty:
        messagebox.showinfo("No Data", "No attendance marked today.")
        return

    # Ensure the export folder exists
    os.makedirs(export_folder, exist_ok=True)
    export_file = os.path.join(export_folder, f"attendance_{today}.csv")
    today_df.to_csv(export_file, index=False)
    messagebox.showinfo("Export Successful", f"Today's attendance exported as {export_file}")

# Tkinter GUI
root = tk.Tk()
root.title("Face Recognition Attendance System")
root.geometry("400x250")

label = tk.Label(root, text="Attendance System", font=("Arial", 16))
label.pack(pady=20)

start_button = tk.Button(root, text="Start Attendance", command=start_attendance, font=("Arial", 14))
start_button.pack(pady=10)

export_button = tk.Button(root, text="Export Today's Attendance", command=export_attendance, font=("Arial", 14))
export_button.pack(pady=10)

exit_button = tk.Button(root, text="Exit", command=root.quit, font=("Arial", 14))
exit_button.pack(pady=10)

root.mainloop()
