import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture("data/test.mp4")
print("Opened:", cap.isOpened())
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Size:", int(cap.get(3)), "x", int(cap.get(4)))
print("Frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

ok, frame = cap.read()
model = YOLO("yolov8n.pt")
result = model(frame)[0]
result.save("output/first_frame.jpg")
print("Detected objects:", len(result.boxes))