
import os
import csv
import json
import re
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import easyocr
from PIL import Image, ImageTk
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_FOLDER = os.path.join(BASE_DIR, "data", "plate_tests")
MODEL_PATH = os.path.join(BASE_DIR, "models", "plate_detector.pt")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

PROGRESS_FILE = os.path.join(OUTPUT_FOLDER, "progress.json")
CSV_FILE = os.path.join(OUTPUT_FOLDER, "annotations.csv")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------------- LOAD MODELS ----------------

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

print("Loading EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False)

print("Models loaded successfully!")

# ---------------- HELPER FUNCTIONS ----------------

def clean_text(text):
    text = text.upper()
    return re.sub(r"[^A-Z0-9]", "", text)



def detect_plate(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return ""

    # 1. Detect number plate using YOLO
    results = model.predict(image, conf=0.25, verbose=False)

    best_crop = None
    best_confidence = -1

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            confidence = float(box.conf[0])

            if confidence > best_confidence:
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                best_crop = image[
                    max(0, y1):min(image.shape[0], y2),
                    max(0, x1):min(image.shape[1], x2)
                ]

                best_confidence = confidence

    # Stop if YOLO cannot detect a plate
    if best_crop is None or best_crop.size == 0:
        print("No number plate detected:", image_path)
        return ""

    # 2. Improve image quality
    gray = cv2.cvtColor(best_crop, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # 3. Read text using EasyOCR
    ocr_results = reader.readtext(enhanced)

    # 4. Sort OCR results from top to bottom,
    # then left to right
    ocr_results = sorted(
        ocr_results,
        key=lambda item: (
            sum(point[1] for point in item[0]) / 4,
            sum(point[0] for point in item[0]) / 4
        )
    )

    combined_text = ""

    for item in ocr_results:
        text = clean_text(item[1])
        confidence = float(item[2])

        print("OCR candidate:", text, "Confidence:", confidence)

        combined_text += text

    print("Combined OCR:", combined_text)

    # 5. Match Indian registration number format
    pattern = r"[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}"

    matches = re.findall(pattern, combined_text)

    if matches:
        print("Detected registration:", matches[0])
        return matches[0]

    print("Could not confidently match registration format.")
    return combined_text
    
# ---------------- ANNOTATION APPLICATION ----------------

class AnnotationApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Indian Number Plate Annotation Tool")
        self.root.geometry("1050x750")

        if not os.path.isdir(IMAGE_FOLDER):
            messagebox.showerror(
                "Folder missing",
                f"Image folder not found:\n{IMAGE_FOLDER}"
            )
            root.destroy()
            return

        if not os.path.isfile(MODEL_PATH):
            messagebox.showerror(
                "Model missing",
                f"YOLO model not found:\n{MODEL_PATH}"
            )
            root.destroy()
            return

        self.images = sorted([
            f for f in os.listdir(IMAGE_FOLDER)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ])

        if not self.images:
            messagebox.showerror(
                "No images",
                "No supported images found in plate_tests."
            )
            root.destroy()
            return

        self.index = 0
        self.annotations = {}
        self.photo = None
        self.current_image = None

        self.load_progress()
        self.create_interface()
        self.show_image()

    # Load previously saved corrections.
    def load_progress(self):
        if os.path.exists(PROGRESS_FILE):
            try:
                with open(PROGRESS_FILE, "r", encoding="utf-8") as file:
                    self.annotations = json.load(file)
            except (json.JSONDecodeError, OSError):
                self.annotations = {}

    # Save corrections automatically.
    def save_progress(self):
        with open(PROGRESS_FILE, "w", encoding="utf-8") as file:
            json.dump(self.annotations, file, indent=4)

    # Build GUI.
    def create_interface(self):

        title = tk.Label(
            self.root,
            text="Indian Number Plate Annotation Tool",
            font=("Arial", 20, "bold")
        )
        title.pack(pady=15)

        self.progress_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 12)
        )
        self.progress_label.pack()

        self.image_label = tk.Label(
            self.root,
            bg="#dddddd",
            width=850,
            height=430
        )
        self.image_label.pack(pady=15)

        self.filename_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 11)
        )
        self.filename_label.pack()

        tk.Label(
            self.root,
            text="Correct number plate text:",
            font=("Arial", 12, "bold")
        ).pack(pady=(10, 3))

        self.text_var = tk.StringVar()

        self.entry = tk.Entry(
            self.root,
            textvariable=self.text_var,
            font=("Arial", 18),
            width=25,
            justify="center"
        )
        self.entry.pack(pady=5)

        self.status_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 10)
        )
        self.status_label.pack()

        buttons = tk.Frame(self.root)
        buttons.pack(pady=18)

        ttk.Button(
            buttons,
            text="Previous",
            command=self.previous_image
        ).grid(row=0, column=0, padx=8)

        ttk.Button(
            buttons,
            text="Save Correction",
            command=self.save_current
        ).grid(row=0, column=1, padx=8)

        ttk.Button(
            buttons,
            text="Next",
            command=self.next_image
        ).grid(row=0, column=2, padx=8)

        ttk.Button(
            buttons,
            text="Export CSV",
            command=self.export_csv
        ).grid(row=0, column=3, padx=8)

        ttk.Button(
            buttons,
            text="Re-run OCR",
            command=self.rerun_ocr
        ).grid(row=0, column=4, padx=8)

    # Display image and prediction.
    def show_image(self):

        filename = self.images[self.index]
        image_path = os.path.join(IMAGE_FOLDER, filename)

        self.current_image = filename

        image = Image.open(image_path).convert("RGB")
        image.thumbnail((850, 430))

        self.photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=self.photo)

        self.filename_label.config(text=filename)

        self.progress_label.config(
            text=f"Image {self.index + 1} of {len(self.images)}"
        )

        if filename in self.annotations:
            prediction = self.annotations[filename]["true_text"]
            status = "Previously saved correction loaded."
        else:
            self.status_label.config(text="Detecting plate and reading text...")
            self.root.update_idletasks()

            prediction = detect_plate(image_path)

            status = "AI prediction loaded. Please verify it."

            self.annotations[filename] = {
                "true_text": prediction,
                "reviewed": False
            }

            self.save_progress()

        self.text_var.set(prediction)
        self.status_label.config(text=status)

    # Save current correction.
    def save_current(self):

        if not self.current_image:
            return

        corrected_text = clean_text(self.text_var.get())

        self.annotations[self.current_image] = {
            "true_text": corrected_text,
            "reviewed": True
        }

        self.save_progress()

        self.status_label.config(
            text="Correction saved successfully!"
        )

    # Next image.
    def next_image(self):

        self.save_current()

        if self.index < len(self.images) - 1:
            self.index += 1
            self.show_image()
        else:
            messagebox.showinfo(
                "Completed",
                "You have reached the last image. Export your CSV!"
            )

    # Previous image.
    def previous_image(self):

        self.save_current()

        if self.index > 0:
            self.index -= 1
            self.show_image()

    # Run detection and OCR again.
    def rerun_ocr(self):

        self.status_label.config(text="Running YOLO and OCR again...")
        self.root.update_idletasks()

        image_path = os.path.join(
            IMAGE_FOLDER,
            self.current_image
        )

        prediction = detect_plate(image_path)

        self.text_var.set(prediction)

        self.status_label.config(
            text="New prediction loaded. Verify before saving."
        )

    # Export CSV.
    def export_csv(self):

        self.save_current()

        try:
            with open(
                CSV_FILE,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                writer = csv.writer(file)

                writer.writerow(["image_name", "true_text"])

                for filename in self.images:

                    data = self.annotations.get(filename, {})

                    writer.writerow([
                        filename,
                        data.get("true_text", "")
                    ])

            messagebox.showinfo(
                "CSV Generated",
                f"CSV saved successfully!\n\n{CSV_FILE}"
            )

        except OSError as error:
            messagebox.showerror("Export Error", str(error))

# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    root = tk.Tk()
    app = AnnotationApp(root)
    root.mainloop()