"""Central paths and Raspberry Pi friendly defaults."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"
INPUT_DIR = PROJECT_DIR / "input"
OUTPUT_DIR = PROJECT_DIR / "output"

DEFAULT_VIDEO = INPUT_DIR / "piano_playing.mp4"
DEFAULT_OUTPUT_VIDEO = OUTPUT_DIR / "recognition.mp4"
DEFAULT_OUTPUT_CSV = OUTPUT_DIR / "recognition.csv"
DEFAULT_OUTPUT_JSON = OUTPUT_DIR / "recognition.json"

DEFAULT_ANALYZE_EVERY = 30

# Fully automatic 88-key calibration. Users normally do not need to expose
# these values on the command line. The outer key-bed ROI comes from the video;
# individual keys use the standard piano geometry so glare cannot shift them.
KEYBOARD_CALIBRATION_FRAMES = 60
KEYBOARD_BRIGHTNESS_THRESHOLD = 150
KEYBOARD_MIN_BRIGHT_FRACTION = 0.25
# Use all seams only through a robust global cubic model. This corrects smooth
# perspective/lens drift while preventing individual reflected edges moving.
KEY_BOUNDARY_REFINEMENT = 1.0
KEY_BOUNDARY_MAX_SHIFT = 0.40
BLACK_KEY_MAX_SHIFT = 0.25

DEFAULT_PRESSURE_HOST = "0.0.0.0"
DEFAULT_PRESSURE_PORT = 5005
DEFAULT_PRESSURE_THRESHOLD = 400.0
DEFAULT_PRESSURE_BASELINE_SAMPLES = 5
