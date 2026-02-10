# app.py
import os
import cv2
import logging
from flask import Flask, render_template, Response, jsonify, abort

from blink_morse import create_detector_predictor, BlinkMorseEngine

# -----------------------------------------------------------------------------
# Flask setup
# -----------------------------------------------------------------------------
app = Flask(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

# -----------------------------------------------------------------------------
# Model / Engine initialization
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "shape_predictor_68_face_landmarks.dat")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find model file at {MODEL_PATH}. "
        "Make sure you've extracted shape_predictor_68_face_landmarks.dat "
        "from the .bz2 and placed it next to app.py."
    )

# Load detector/predictor and engine a single time
detector, predictor, lStart, lEnd, rStart, rEnd = create_detector_predictor(MODEL_PATH)
engine = BlinkMorseEngine(detector, predictor, lStart, lEnd, rStart, rEnd)

# Camera index (0 by default). You can override with env var CAMERA_INDEX.
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

# Optional: default capture size (can reduce CPU usage)
CAP_WIDTH = int(os.environ.get("CAP_WIDTH", "640"))
CAP_HEIGHT = int(os.environ.get("CAP_HEIGHT", "480"))

# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/")
def index():
    """Main UI page (Bootstrap-based)."""
    return render_template("index.html")


def gen_frames():
    """
    Generator that opens the camera, processes frames through the BlinkMorseEngine,
    and yields a multipart MJPEG stream.
    """
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        app.logger.error(f"Could not open camera index {CAMERA_INDEX}.")
        # Yield a single empty frame with an error banner, then stop.
        err_img = (255 * (1 - (cv2.getStructuringElement(cv2.MORPH_RECT, (480, 270)) / 255))).astype("uint8")
        err_bgr = cv2.cvtColor(err_img, cv2.COLOR_GRAY2BGR)
        cv2.putText(err_bgr, "Camera open failed", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        ret, buffer = cv2.imencode(".jpg", err_bgr)
        if ret:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        return

    # Set resolution (may be ignored by some cameras)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                app.logger.warning("Failed to read frame from camera.")
                continue

            # Process with engine (draws overlays + updates state)
            annotated, events, overlay = engine.process(frame)

            # Encode JPEG
            ret, buffer = cv2.imencode(".jpg", annotated)
            if not ret:
                app.logger.warning("JPEG encode failed for a frame.")
                continue

            jpg_bytes = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n")
    finally:
        cap.release()
        app.logger.info("Camera released.")


@app.route("/video_feed")
def video_feed():
    """
    MJPEG video stream route. <img src="/video_feed"> in index.html will show it.
    """
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    """
    Lightweight status endpoint the frontend polls for live numbers/text.
    Returns:
      - ear: latest Eye Aspect Ratio (float)
      - morse_char: latest glyph ('.', '-', '/', or '')
      - translated_total: full decoded text so far
    """
    try:
        return jsonify({
            "ear": float(engine.last_ear),
            "morse_char": engine.morse_char,
            "translated_total": engine.get_translated_total(),
        })
    except Exception as e:
        app.logger.exception("Error in /status: %s", e)
        return jsonify({"error": "status_unavailable"}), 500


@app.route("/health")
def health():
    """Basic health check."""
    return jsonify({"ok": True})


# -----------------------------------------------------------------------------
# Entry
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # threaded=True keeps the MJPEG stream responsive while serving /status, etc.
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
