import cv2
import threading
import time
import numpy as np
from ultralytics import YOLO
from scipy.spatial import distance as dist
from collections import defaultdict
from flask import Flask, Response, jsonify, render_template
from scipy.optimize import linear_sum_assignment
import os
from dotenv import load_dotenv
import logging
from queue import Queue

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Flask Application Setup ---
app = Flask(__name__)

# --- Configuration ---
load_dotenv()
RTSP_USERNAME = os.getenv("RTSP_USERNAME", "hack")
RTSP_PASSWORD = os.getenv("RTSP_PASSWORD", "sf10xhack")
RTSP_IP = os.getenv("RTSP_IP", "24.23.132.77")
RTSP_PORT = os.getenv("RTSP_PORT", "8080")
RTSP_CHANNEL = os.getenv("RTSP_CHANNEL", "1")
RTSP_SUBTYPE = os.getenv("RTSP_SUBTYPE", "0")

STREAM_URL = f"rtsp://{RTSP_USERNAME}:{RTSP_PASSWORD}@{RTSP_IP}:{RTSP_PORT}/cam/realmonitor?channel={RTSP_CHANNEL}&subtype={RTSP_SUBTYPE}"

model = YOLO('yolov8n.pt')

# --- Global State and Locks ---
frame_lock = threading.Lock()
frame_queue = Queue(maxsize=10)
latest_frame = None
alerts = {
    "accident": False,
    "passout": False,
    "fire": False,
    "stationary_on_side": [], # List of IDs of stationary cars on the side
    "stationary_on_side_count": 0, # New counter for stationary cars on the side
    "car_count": 0,
    "person_count": 0
}
tracked_objects = {}
person_status = {}
# This dictionary now tracks a count of consecutive frames where a car is stationary
stopped_frame_counts = defaultdict(int)

def create_placeholder_frame():
    """Generates a placeholder frame when the stream is down."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    text = "RTSP Stream Down / Not Connected"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(text, font, 1, 2)
    text_x = (frame.shape[1] - text_size[0]) // 2
    text_y = (frame.shape[0] + text_size[1]) // 2
    cv2.putText(frame, text, (text_x, text_y), font, 1, (255, 255, 255), 2)
    return frame

def capture_frames():
    """Captures frames from the RTSP stream and puts them in a queue."""
    global latest_frame
    logger.info(f"Attempting to connect to RTSP stream: {STREAM_URL}")
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        logger.error(f"Failed to open RTSP stream at {STREAM_URL}")
        with frame_lock:
            latest_frame = create_placeholder_frame()
        return

    logger.info("RTSP stream connected successfully.")
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Lost RTSP stream, attempting to reconnect...")
            cap.release()
            cap = cv2.VideoCapture(STREAM_URL)
            if not cap.isOpened():
                logger.error("Reconnection failed. Displaying placeholder frame.")
                with frame_lock:
                    latest_frame = create_placeholder_frame()
                time.sleep(5)
                continue
            else:
                logger.info("Reconnected to RTSP stream.")
                continue

        if not frame_queue.full():
            frame_queue.put(frame)
        else:
            logger.warning("Frame queue is full, dropping frame.")
        
        # Add a small delay to limit the frame rate and prevent the queue from overflowing
        time.sleep(0.033)  # This will limit the capture rate to approximately 30 FPS
        
    cap.release()

class CarTracker:
    """Manages object tracking using the Hungarian algorithm for association."""
    def __init__(self, max_disappeared=15):
        self.tracked_objects = {}
        self.next_object_id = 0
        self.max_disappeared = max_disappeared
        self.person_status = {}

    def update(self, new_centroids, new_boxes, new_classes, new_confidences):
        """Updates tracked objects using the Hungarian algorithm."""
        if not self.tracked_objects:
            for i in range(len(new_centroids)):
                self._register_new_object(new_centroids[i], new_boxes[i], new_classes[i], new_confidences[i])
            return

        existing_centroids = np.array([obj["centroid"] for obj in self.tracked_objects.values()])
        new_centroids_np = np.array(new_centroids)

        if existing_centroids.size == 0 and new_centroids_np.size == 0:
            return
        if existing_centroids.size == 0:
            for i in range(len(new_centroids)):
                self._register_new_object(new_centroids[i], new_boxes[i], new_classes[i], new_confidences[i])
            return

        D = dist.cdist(existing_centroids, new_centroids_np)
        row_indices, col_indices = linear_sum_assignment(D)

        matched_object_ids = set()
        matched_detection_indices = set()
        for row, col in zip(row_indices, col_indices):
            object_id = list(self.tracked_objects.keys())[row]
            distance = D[row, col]
            
            if distance < 150:
                self._update_object(object_id, new_centroids[col], new_boxes[col], new_classes[col], new_confidences[col])
                matched_object_ids.add(object_id)
                matched_detection_indices.add(col)

        for i in range(len(new_centroids)):
            if i not in matched_detection_indices:
                self._register_new_object(new_centroids[i], new_boxes[i], new_classes[i], new_confidences[i])

        to_remove = []
        for obj_id, obj_data in self.tracked_objects.items():
            if obj_id not in matched_object_ids:
                obj_data["disappeared"] += 1
                if obj_data["disappeared"] > self.max_disappeared:
                    to_remove.append(obj_id)
        
        for obj_id in to_remove:
            logger.info(f"Removing object ID {obj_id} (disappeared for {self.tracked_objects[obj_id]['disappeared']} frames)")
            self.tracked_objects.pop(obj_id, None)

    def _update_object(self, obj_id, new_centroid, new_box, new_class, new_confidence):
        """Updates an existing tracked object with new data."""
        global stopped_frame_counts
        
        obj_data = self.tracked_objects[obj_id]
        prev_pos = obj_data["centroid"]
        prev_time = obj_data["last_time"]
        curr_time = time.time()
        dist_moved = dist.euclidean(new_centroid, prev_pos)
        dt = curr_time - prev_time
        speed = dist_moved / dt if dt > 0 else 0
        
        # Update stopped status with a persistence check
        if speed < 1.0:
            stopped_frame_counts[obj_id] += 1
            if stopped_frame_counts[obj_id] > 5: # Mark as stopped after 5 consecutive frames
                obj_data["status"] = "stopped"
        else:
            stopped_frame_counts[obj_id] = 0
            obj_data["status"] = "normal"
        
        obj_data["centroid"] = new_centroid
        obj_data["box"] = new_box
        obj_data["class"] = new_class
        obj_data["confidence"] = new_confidence
        obj_data["disappeared"] = 0
        obj_data["speed"] = speed
        obj_data["last_pos"] = new_centroid
        obj_data["last_time"] = curr_time

    def _register_new_object(self, new_centroid, new_box, new_class, new_confidence):
        """Registers a new object that was not matched."""
        self.tracked_objects[self.next_object_id] = {
            "centroid": new_centroid,
            "box": new_box,
            "class": new_class,
            "confidence": new_confidence,
            "disappeared": 0,
            "speed": 0,
            "last_pos": new_centroid,
            "last_time": time.time(),
            "status": "normal"
        }
        logger.info(f"Registered new object ID {self.next_object_id} (class: {new_class}, confidence: {new_confidence:.2f})")
        self.next_object_id += 1

    def get_tracked_objects(self):
        """Returns the dictionary of tracked objects."""
        return self.tracked_objects

tracker = CarTracker(max_disappeared=15)

def detect_fire(frame):
    """Detects potential fire in a frame based on simple color analysis."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)
    
    fire_pixel_count = cv2.countNonZero(mask)
    total_pixels = frame.shape[0] * frame.shape[1]
    fire_percentage = (fire_pixel_count / total_pixels) * 100

    if fire_percentage > 0.1:
        logger.warning(f"Potential fire detected! Fire-like pixels: {fire_percentage:.2f}%")
        return True
    return False

def is_in_safe_zone(box, frame_width, safe_zone_percentage=0.15):
    """Checks if a car's bounding box is within the safe zone on the side of the road."""
    x1, _, x2, _ = box
    safe_zone_width = frame_width * safe_zone_percentage
    # Check if the car is on the left side or the right side
    if x1 < safe_zone_width or x2 > (frame_width - safe_zone_width):
        return True
    return False

def detect_accidents():
    """Detects car accidents based on proximity and prolonged stops."""
    global alerts, stopped_frame_counts, latest_frame
    alerts["accident"] = False
    alerts["stationary_on_side"] = []
    alerts["stationary_on_side_count"] = 0 # Reset the count at the beginning of each frame

    tracked_objects_data = tracker.get_tracked_objects()
    car_ids = [obj_id for obj_id, data in tracked_objects_data.items()
               if data.get("class") in [2, 3, 5, 7] and data["disappeared"] == 0]
    alerts["car_count"] = len(car_ids)

    # Clean up counts for objects that are no longer tracked
    tracked_keys = set(tracked_objects_data.keys())
    for k in list(stopped_frame_counts.keys()):
        if k not in tracked_keys:
            del stopped_frame_counts[k]
    
    frame_width = latest_frame.shape[1] if latest_frame is not None else 640
    
    for i in car_ids:
        data_i = tracked_objects_data[i]
        box_i = data_i.get("box")

        if box_i and data_i["status"] == "stopped":
            # Check for prolonged stopping with a more sensitive threshold
            # Changed from 300 to 90 frames (~3 seconds)
            if stopped_frame_counts[i] > 90:
                # Check if the stopped car is NOT in the safe zone
                if not is_in_safe_zone(box_i, frame_width):
                    alerts["accident"] = True
                else:
                    alerts["stationary_on_side"].append(i)
                    alerts["stationary_on_side_count"] += 1 # Increment the new counter
        
        for j in car_ids:
            if j <= i:
                continue
            box_j = tracked_objects_data[j].get("box")
            if box_i is None or box_j is None:
                continue

            # Calculate Intersection over Union (IoU) for collision detection
            x1_i, y1_i, x2_i, y2_i = box_i
            x1_j, y1_j, x2_j, y2_j = box_j
            xA = max(x1_i, x1_j)
            yA = max(y1_i, y1_j)
            xB = min(x2_i, x2_j)
            yB = min(y2_i, y2_j)
            inter_area = max(0, xB - xA + 1) * max(0, yB - yA + 1)
            box_i_area = (x2_i - x1_i + 1) * (y2_i - y1_i + 1)
            box_j_area = (x2_j - x1_j + 1) * (y2_j - y1_j + 1)
            union_area = float(box_i_area + box_j_area - inter_area)
            if union_area > 0:
                iou = inter_area / union_area
                if iou > 0.3:
                    alerts["accident"] = True
                    logger.warning(f"Accident detected between car {i} and {j} (IOU: {iou:.2f})")

    logger.info(f"Car count: {alerts['car_count']}, Accident alert: {alerts['accident']}, Stationary on side: {alerts['stationary_on_side_count']}")

def detect_passouts(frame):
    """Detects pass-outs based on a person's orientation and lack of movement."""
    global alerts
    alerts["passout"] = False
    tracked_objects_data = tracker.get_tracked_objects()
    person_ids = [obj_id for obj_id, data in tracked_objects_data.items()
                  if data.get("class") == 0 and data["disappeared"] == 0]
    alerts["person_count"] = len(person_ids)
    current_time = time.time()

    for pid in person_ids:
        data = tracked_objects_data[pid]
        x1, y1, x2, y2 = data.get("box", (0, 0, 0, 0))
        width = x2 - x1
        height = y2 - y1
        
        ratio = height / (width + 1e-5)
        
        last_move_time = tracker.person_status.get(pid, {}).get("last_move_time", current_time)
        last_centroid = tracker.person_status.get(pid, {}).get("centroid", None)
        moved = True

        if last_centroid is not None:
            dist_moved = dist.euclidean(data["centroid"], last_centroid)
            if dist_moved < 10:
                moved = False
                if (current_time - last_move_time) > 3 and ratio < 0.7:
                    alerts["passout"] = True
                    cv2.putText(frame, "POSSIBLE PASS-OUT!", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    logger.warning(f"Pass-out detected for person ID {pid}")
        
        tracker.person_status[pid] = {
            "last_move_time": current_time if moved else last_move_time,
            "centroid": data["centroid"],
            "collapsed_posture": ratio < 0.7
        }
    logger.info(f"Person count: {alerts['person_count']}, Pass-out alert: {alerts['passout']}")

def annotate_frame(frame):
    """Annotates the frame with bounding boxes, IDs, and alert status."""
    tracked_objects_data = tracker.get_tracked_objects()
    for obj_id, obj_data in tracked_objects_data.items():
        if obj_data["disappeared"] > 0:
            continue

        x1, y1, x2, y2 = obj_data["box"]
        obj_class = obj_data["class"]
        confidence = obj_data["confidence"]
        speed = obj_data["speed"]
        status = obj_data["status"]

        color = (0, 255, 0)
        label = f"ID {obj_id} {model.names[obj_class]} ({confidence:.2f})"

        if obj_class == 0 and status == "passout":
            color = (0, 0, 255)
            label += " PASS-OUT!"
        elif obj_class in [2, 3, 5, 7]:
            label += f" Speed: {speed:.1f}px/s"
            if status == "stopped":
                color = (0, 165, 255) # Orange for stopped car
                label += " STOPPED"
            if alerts["accident"]:
                color = (0, 0, 255) # Red for accident involved car
            if obj_id in alerts["stationary_on_side"]:
                color = (255, 255, 0) # Yellow for stationary car on the side
                label += " ON SIDE"


        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    alert_text = []
    if alerts["accident"]:
        alert_text.append("ACCIDENT!")
    if alerts["passout"]:
        alert_text.append("PASSOUT!")
    if alerts["fire"]:
        alert_text.append("FIRE!")

    if alert_text:
        cv2.putText(frame, " ".join(alert_text), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Combined display for car count and stationary on side count
    car_count_text = f"Cars: {alerts['car_count']} ({alerts['stationary_on_side_count']} on side)"
    cv2.putText(frame, car_count_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"People: {alerts['person_count']}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def process_frames():
    """Processes frames from the queue for detection and tracking."""
    global latest_frame
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            
            results = model(frame, verbose=False)[0]
            centroids, boxes, classes, confidences = [], [], [], []
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < 0.5 or cls not in [0, 2, 3, 5, 7]:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                centroids.append(((x1 + x2) // 2, (y1 + y2) // 2))
                boxes.append((x1, y1, x2, y2))
                classes.append(cls)
                confidences.append(conf)
            
            tracker.update(centroids, boxes, classes, confidences)
            
            detect_accidents()
            detect_passouts(frame)
            alerts["fire"] = detect_fire(frame)
            
            annotate_frame(frame)
            with frame_lock:
                latest_frame = frame.copy()
        
        time.sleep(0.01)

def generate_mjpeg():
    """Yields frames in MJPEG format for web streaming."""
    global latest_frame
    while True:
        with frame_lock:
            frame_to_show = latest_frame if latest_frame is not None else create_placeholder_frame()
            _, buffer = cv2.imencode('.jpg', frame_to_show)
            frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Flask Routes ---
@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streams the video feed."""
    return Response(generate_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/alerts')
def get_alerts():
    """Returns current alerts as JSON."""
    global alerts
    return jsonify(alerts)

@app.route('/people_count')
def people_count():
    """Returns current people count as JSON."""
    global alerts
    return jsonify({"people_count": alerts["person_count"]})

@app.route('/car_count')
def car_count():
    """Returns current car count as JSON."""
    global alerts
    return jsonify({"car_count": alerts["car_count"]})

@app.route('/stationary_count')
def stationary_count():
    """Returns current count of stationary cars on the side."""
    global alerts
    return jsonify({"stationary_on_side_count": alerts["stationary_on_side_count"]})

# --- Main Execution ---
if __name__ == '__main__':
    logger.info("Starting surveillance system")
    threading.Thread(target=capture_frames, daemon=True).start()
    threading.Thread(target=process_frames, daemon=True).start()
    app.run(debug=True, port=5050, host='localhost')
