# blink_morse.py
# Flask-friendly refactor: stateful engine + per-frame processing.
# Requires: dlib, opencv-python, imutils, numpy, scipy
#
# Usage pattern inside your Flask video generator:
#   from blink_morse import create_detector_predictor, BlinkMorseEngine
#   detector, predictor, lStart, lEnd, rStart, rEnd = create_detector_predictor("shape_predictor_68_face_landmarks.dat")
#   engine = BlinkMorseEngine(detector, predictor, lStart, lEnd, rStart, rEnd)
#   ...
#   frame, events, overlay = engine.process(frame)
#   # 'events' contains any newly "typed" characters (decoded text) since last frame.

from scipy.spatial import distance as dist
from imutils import face_utils
import numpy as np
import imutils
import dlib
import cv2

import morse_code
import constants


def eye_aspect_ratio(eye_pts):
    """
    Compute Eye Aspect Ratio (EAR) for an eye given its 6 landmark points.
    eye_pts: np.ndarray of shape (6, 2)
    """
    A = dist.euclidean(eye_pts[1], eye_pts[5])
    B = dist.euclidean(eye_pts[2], eye_pts[4])
    C = dist.euclidean(eye_pts[0], eye_pts[3])
    ear = (A + B) / (2.0 * C + 1e-8)
    return ear


def create_detector_predictor(predictor_path: str):
    """
    Load a dlib frontal face detector and shape predictor.
    Returns: (detector, predictor, lStart, lEnd, rStart, rEnd)
    """
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    return detector, predictor, lStart, lEnd, rStart, rEnd


class BlinkMorseEngine:
    """
    Stateful engine that:
      - tracks EAR over frames
      - converts blinks to Morse ('.' or '-')
      - inserts '/' between characters and ' ' (via '¦/') between words
      - converts Morse to text events you can display
    """

    def __init__(self, detector, predictor, lStart, lEnd, rStart, rEnd):
        self.detector = detector
        self.predictor = predictor
        self.lStart = lStart
        self.lEnd = lEnd
        self.rStart = rStart
        self.rEnd = rEnd

        # State counters/flags (mirroring the original script)
        self.COUNTER = 0
        self.BREAK_COUNTER = 0  # kept, but not used to quit in Flask
        self.EYES_OPEN_COUNTER = 0
        self.CLOSED_EYES = False
        self.WORD_PAUSE = False
        self.PAUSED = False

        # Buffers
        self.total_morse = ""
        self.morse_word = ""
        self.morse_char = ""  # recent glyph for on-frame overlay

        # Latest EAR to overlay
        self.last_ear = 0.0

    def _update_with_open_eyes(self, events):
        """
        Called when EAR is above threshold.
        Decides whether to add dot/dash (if just transitioned from closed),
        character pause '/', or word pause '¦/' and emits decoded text as events.
        """
        # If eyes weren't closed long enough to trigger break, reset break counter
        if self.BREAK_COUNTER < constants.BREAK_LOOP_FRAMES:
            self.BREAK_COUNTER = 0

        self.EYES_OPEN_COUNTER += 1

        # Dash: eyes closed long time
        if self.COUNTER >= constants.EYE_AR_CONSEC_FRAMES_CLOSED:
            self.morse_word += "-"
            self.total_morse += "-"
            self.morse_char = "-"
            # reset
            self.COUNTER = 0
            self.CLOSED_EYES = False
            self.PAUSED = True
            self.EYES_OPEN_COUNTER = 0

        # Dot: eyes closed short time (but long enough to be a blink)
        elif self.CLOSED_EYES:
            self.morse_word += "."
            self.total_morse += "."
            self.morse_char = "."
            # Leave COUNTER at 1 (to avoid immediate repeat), as in original
            self.COUNTER = 1
            self.CLOSED_EYES = False
            self.PAUSED = True
            self.EYES_OPEN_COUNTER = 0

        # Character boundary if we had a pause after a char
        elif self.PAUSED and (self.EYES_OPEN_COUNTER >= constants.PAUSE_CONSEC_FRAMES):
            self.morse_word += "/"
            self.total_morse += "/"
            self.morse_char = "/"
            self.PAUSED = False
            self.WORD_PAUSE = True
            self.CLOSED_EYES = False
            self.EYES_OPEN_COUNTER = 0

            # Emit decoded character(s) from the completed morse_word
            decoded = morse_code.from_morse(self.morse_word)
            if decoded:
                events.append(decoded)
            self.morse_word = ""

        # Word boundary: additional open pause after the char pause
        elif self.WORD_PAUSE and self.EYES_OPEN_COUNTER >= constants.WORD_PAUSE_CONSEC_FRAMES:
            # "/" already added for char pause; "¦" decodes to space
            self.total_morse += "¦/"
            self.morse_char = ""
            self.WORD_PAUSE = False
            self.CLOSED_EYES = False
            self.EYES_OPEN_COUNTER = 0

            decoded_space = morse_code.from_morse("¦/")
            if decoded_space:
                events.append(decoded_space)

    def _update_with_closed_eyes(self):
        """
        Called when EAR is below threshold; increments counters and sets flags.
        """
        self.COUNTER += 1
        self.BREAK_COUNTER += 1

        if self.COUNTER >= constants.EYE_AR_CONSEC_FRAMES:
            self.CLOSED_EYES = True

        # Reset on-screen morse if it had just been "/"
        if not self.PAUSED:
            self.morse_char = ""

        # We keep BREAK_COUNTER logic (originally to exit the program),
        # but in a Flask app we generally do not auto-terminate.

    def process(self, frame_bgr):
        """
        Process a single BGR frame from OpenCV.
        Returns:
            annotated_frame_bgr, events, overlay_dict
        where:
            - events: list of decoded text strings (new since last frame)
            - overlay_dict: {"ear": float, "morse_char": str}
        """
        events = []
        # Resize for consistency/perf (matches original width 450)
        frame = imutils.resize(frame_bgr, width=450)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rects = self.detector(gray, 0)

        if len(rects) > 0:
            # Take the first face
            rect = rects[0]
            shape = self.predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[self.lStart:self.lEnd]
            rightEye = shape[self.rStart:self.rEnd]
            left_ear = eye_aspect_ratio(leftEye)
            right_ear = eye_aspect_ratio(rightEye)
            ear = (left_ear + right_ear) / 2.0
            self.last_ear = ear

            # Eye hulls for drawing
            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

            # Threshold logic
            if ear < constants.EYE_AR_THRESH:
                self._update_with_closed_eyes()
            else:
                self._update_with_open_eyes(events)

            # Overlays (EAR and the most recent morse glyph)
            cv2.putText(
                frame, f"EAR: {ear:.2f}", (300, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )
            cv2.putText(
                frame, f"{self.morse_char}", (100, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2
            )
        else:
            # No face: gently decay the open counter to avoid accidental pauses
            self.EYES_OPEN_COUNTER = max(0, self.EYES_OPEN_COUNTER - 1)

            cv2.putText(
                frame, "No face detected", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )

        overlay = {"ear": float(self.last_ear), "morse_char": self.morse_char}
        return frame, events, overlay

    # Optional helpers for final summary if you want to show it somewhere:
    def get_total_morse(self):
        return self.total_morse

    def get_translated_total(self):
        return morse_code.from_morse(self.total_morse)
