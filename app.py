import os
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

import cv2
import mediapipe as mp
from ultralytics import YOLO
from collections import deque
from flask import Flask, render_template, Response, jsonify

app = Flask(__name__)

# Load model
model = YOLO("finale.pt")

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

pred_buffer = deque(maxlen=10)
CONFIDENCE_THRESHOLD = 0.8
current_prediction = {"letter": "", "confidence": 0}
frame_count = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def generate_frames():
    global current_prediction, frame_count
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            all_x, all_y = [], []
            for hand_landmarks in results.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    all_x.append(int(lm.x * w))
                    all_y.append(int(lm.y * h))
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            padding = 30
            x_min = max(min(all_x) - padding, 0)
            y_min = max(min(all_y) - padding, 0)
            x_max = min(max(all_x) + padding, w)
            y_max = min(max(all_y) + padding, h)

            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            hand_crop = frame[y_min:y_max, x_min:x_max]

            if hand_crop.size > 0 and frame_count % 2 == 0:
                prediction = model.predict(source=hand_crop, imgsz=224, verbose=False)
                probs = prediction[0].probs
                if probs is not None:
                    class_id = probs.top1
                    confidence = float(probs.top1conf)
                    class_name = model.names[class_id]

                    if confidence >= CONFIDENCE_THRESHOLD:
                        pred_buffer.append((class_name, confidence))
                        names_only = [p[0] for p in pred_buffer]
                        smooth_pred = max(set(names_only), key=names_only.count)
                        avg_conf = sum(p[1] for p in pred_buffer if p[0] == smooth_pred) / names_only.count(smooth_pred)
                        current_prediction = {"letter": smooth_pred, "confidence": round(avg_conf, 2)}
        else:
            pred_buffer.clear()
            current_prediction = {"letter": "", "confidence": 0}

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index3.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/prediction')
def prediction():
    return jsonify(current_prediction)

if __name__ == '__main__':
    app.run(debug=False, threaded=True)