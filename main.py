# Real-Time Object Detection & Tracking with YOLOv8 + DeepSORT
# Run: python main.py

import cv2
import random
import time
import threading
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import defaultdict, Counter
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLOv8 model
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30, n_init=3)

colors = {}
trail_history = defaultdict(list)
object_counts = []
class_counts = Counter()
timestamps = []

cap = cv2.VideoCapture(0)
prev_time = 0

def live_plot():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    plt.tight_layout()

    def update(frame):
        ax1.clear()
        ax2.clear()
        ax1.plot(timestamps, object_counts, color="blue", marker="o")
        ax1.set_title("Objects Over Time")
        ax1.set_xlabel("Frame")
        ax1.set_ylabel("Count")
        if class_counts:
            labels, values = zip(*class_counts.items())
            ax2.bar(labels, values, color="orange")
            ax2.set_title("Class Distribution")
            ax2.set_xlabel("Classes")
            ax2.set_ylabel("Frequency")

    ani = animation.FuncAnimation(fig, update, interval=1000)
    plt.show()

threading.Thread(target=live_plot, daemon=True).start()

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, verbose=False)
    detections = []
    current_classes = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            current_classes.append(label)
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        x1, y1, x2, y2 = track.to_ltrb()
        track_id = track.track_id
        label = track.get_det_class()
        if track_id not in colors:
            colors[track_id] = [random.randint(0, 255) for _ in range(3)]
        color = colors[track_id]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        text = f"{label}-{track_id}"
        cv2.putText(frame, text, (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        trail_history[track_id].append(center)
        if len(trail_history[track_id]) > 30:
            trail_history[track_id].pop(0)
        for i in range(1, len(trail_history[track_id])):
            cv2.line(frame, trail_history[track_id][i - 1], trail_history[track_id][i], color, 2)

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)

    frame_idx += 1
    timestamps.append(frame_idx)
    object_counts.append(len(current_classes))
    class_counts.update(current_classes)

    cv2.imshow("✨ Stylish Object Detection & Tracking ✨", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
