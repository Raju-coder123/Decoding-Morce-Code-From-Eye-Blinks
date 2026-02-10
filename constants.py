# constants.py

# Eye Aspect Ratio (EAR) threshold:
# if EAR < this value, the eye is considered closed.
EYE_AR_THRESH = 0.26

# Number of consecutive frames the EAR must be below the threshold
# to register as a blink (dot).
EYE_AR_CONSEC_FRAMES = 4

# Number of consecutive frames the EAR must be below the threshold
# to register as a long blink (dash).
EYE_AR_CONSEC_FRAMES_CLOSED = 12

# Number of consecutive frames the EAR must be above the threshold
# to register the pause between characters ("/").
PAUSE_CONSEC_FRAMES = 25

# Additional consecutive open-eye frames (beyond PAUSE_CONSEC_FRAMES)
# needed to register a word pause (¦/ → space).
WORD_PAUSE_CONSEC_FRAMES = 35

# Number of consecutive closed-eye frames that (in the original script)
# would exit the program. In Flask/web usage, you may not need this.
BREAK_LOOP_FRAMES = 60
