from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config.settings import (
    DEFAULT_VIDEO,
    MODEL_PATH as CONFIG_MODEL_PATH,
    OUTPUT_DIR as CONFIG_OUTPUT_DIR,
)
from modules.pressure_receiver import PressureReceiver, apply_pressure


# ============================================================
# 基本設定
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = CONFIG_MODEL_PATH

INPUT_VIDEO_PATH = (
    BASE_DIR
    / "input"
    / DEFAULT_VIDEO.name
)

OUTPUT_DIR = CONFIG_OUTPUT_DIR

OUTPUT_VIDEO_PATH = (
    OUTPUT_DIR
    / "fingertip_result.mp4"
)

OUTPUT_CSV_PATH = (
    OUTPUT_DIR
    / "fingertip_result.csv"
)

OUTPUT_JSON_PATH = (
    OUTPUT_DIR
    / "fingertip_result.json"
)


# ------------------------------------------------------------
# 輸入模式
# ------------------------------------------------------------
#
# "video"  ：讀取影片測試
# "camera" ：使用攝影機
#
INPUT_MODE = "video"

# 使用攝影機時的編號
CAMERA_INDEX = 0

# 攝影機希望使用的解析度
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30


# ------------------------------------------------------------
# 畫面規則
# ------------------------------------------------------------

# 演算法畫面不要鏡像
MIRRORED = False

# 演算法畫面不要旋轉
ROTATION_DEGREES = 0

# 座標名稱
COORDINATE_SYSTEM = "camera_raw"

# 攝影機來源名稱
SOURCE_ID = "camera_0"


# ------------------------------------------------------------
# 辨識參數
# ------------------------------------------------------------

MAX_HANDS = 2

MIN_HAND_DETECTION_CONFIDENCE = 0.70
MIN_HAND_PRESENCE_CONFIDENCE = 0.70
MIN_TRACKING_CONFIDENCE = 0.70


# ------------------------------------------------------------
# 平滑參數
# ------------------------------------------------------------

# 越小越平滑，但反應越慢
SMOOTHING_ALPHA = 0.35

# 一般指尖單幀最大跳動比例
MAX_JUMP_RATIO = 0.08

# 拇指採用更嚴格限制
THUMB_MAX_JUMP_RATIO = 0.055

# 發生異常時最多維持前一可靠點幾幀
MAX_REJECTED_FRAMES = 5


# ============================================================
# MediaPipe 指尖編號
# ============================================================

FINGER_TIPS = {
    4: "thumb",
    8: "index",
    12: "middle",
    16: "ring",
    20: "little",
}



HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    (0, 17),
]


# ============================================================
# 指尖穩定器
# ============================================================

@dataclass
class PointState:
    x: float
    y: float
    rejected_frames: int = 0


class FingertipStabilizer:
    """
    指尖座標穩定器。

    功能：
    1. EMA 平滑
    2. 排除單幀大幅跳動
    3. 拇指使用更嚴格限制
    """

    def __init__(
        self,
        alpha: float,
        max_jump_ratio: float,
        thumb_max_jump_ratio: float,
        max_rejected_frames: int,
    ) -> None:
        self.alpha = alpha
        self.max_jump_ratio = max_jump_ratio
        self.thumb_max_jump_ratio = (
            thumb_max_jump_ratio
        )
        self.max_rejected_frames = (
            max_rejected_frames
        )

        self.states: dict[
            tuple[str, str],
            PointState,
        ] = {}

    def reset(self) -> None:
        """清除所有手指追蹤狀態。"""

        self.states.clear()

    def update(
        self,
        tracking_hand_id: str,
        finger_name: str,
        raw_x: int,
        raw_y: int,
        frame_width: int,
        frame_height: int,
        force_reject: bool = False,
    ) -> tuple[int, int, bool]:
        """
        回傳：
        stable_x、stable_y、accepted

        accepted=False：
        此影格的原始點被判斷為異常，
        暫時使用上一個可靠位置。
        """

        key = (
            tracking_hand_id,
            finger_name,
        )

        previous = self.states.get(key)

        if previous is None:
            self.states[key] = PointState(
                x=float(raw_x),
                y=float(raw_y),
                rejected_frames=0,
            )

            return raw_x, raw_y, True

        distance = math.hypot(
            raw_x - previous.x,
            raw_y - previous.y,
        )

        frame_diagonal = math.hypot(
            frame_width,
            frame_height,
        )

        if finger_name == "thumb":
            maximum_jump = (
                frame_diagonal
                * self.thumb_max_jump_ratio
            )
        else:
            maximum_jump = (
                frame_diagonal
                * self.max_jump_ratio
            )

        should_reject = (
            force_reject
            or distance > maximum_jump
        )

        if should_reject:
            previous.rejected_frames += 1

            if (
                previous.rejected_frames
                <= self.max_rejected_frames
            ):
                return (
                    int(round(previous.x)),
                    int(round(previous.y)),
                    False,
                )

            # 連續數幀都出現在新位置，
            # 視為手指真的移動到新位置。
            self.states[key] = PointState(
                x=float(raw_x),
                y=float(raw_y),
                rejected_frames=0,
            )

            return raw_x, raw_y, True

        stable_x = (
            self.alpha * raw_x
            + (1.0 - self.alpha) * previous.x
        )

        stable_y = (
            self.alpha * raw_y
            + (1.0 - self.alpha) * previous.y
        )

        self.states[key] = PointState(
            x=stable_x,
            y=stable_y,
            rejected_frames=0,
        )

        return (
            int(round(stable_x)),
            int(round(stable_y)),
            True,
        )


# ============================================================
# 手部辨識模組
# ============================================================

class HandTracker:
    """
    可直接接收主程式傳入的同一張 frame。

    輸入：
        原始 BGR 影像

    輸出：
        camera_raw 原圖座標
    """

    def __init__(
        self,
        model_path: Path,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"找不到模型檔：{model_path}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=(
                MIN_HAND_DETECTION_CONFIDENCE
            ),
            min_hand_presence_confidence=(
                MIN_HAND_PRESENCE_CONFIDENCE
            ),
            min_tracking_confidence=(
                MIN_TRACKING_CONFIDENCE
            ),
        )

        self.landmarker = (
            vision.HandLandmarker
            .create_from_options(options)
        )

        self.stabilizer = FingertipStabilizer(
            alpha=SMOOTHING_ALPHA,
            max_jump_ratio=MAX_JUMP_RATIO,
            thumb_max_jump_ratio=(
                THUMB_MAX_JUMP_RATIO
            ),
            max_rejected_frames=(
                MAX_REJECTED_FRAMES
            ),
        )

    def close(self) -> None:
        self.landmarker.close()

    def detect_hands(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
        frame_index: int,
    ) -> dict[str, Any]:
        """
        對傳入的原始影格進行手部辨識。

        注意：
        frame 必須和琴鍵辨識模組使用的
        是同一張原始影格。
        """

        if frame is None or frame.size == 0:
            raise ValueError("收到空白 frame")

        frame_height, frame_width = (
            frame.shape[:2]
        )

        # 不裁切、不縮放、不鏡像、不旋轉。
        # MediaPipe 使用 RGB。
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        rgb_frame = np.ascontiguousarray(
            rgb_frame
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        output: dict[str, Any] = {
            "source_id": SOURCE_ID,
            "coordinate_system": (
                COORDINATE_SYSTEM
            ),
            "frame_width": frame_width,
            "frame_height": frame_height,
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "mirrored": MIRRORED,
            "rotation": ROTATION_DEGREES,
            "hands": [],
        }

        detected_hands = []

        for hand_index, landmarks in enumerate(
            result.hand_landmarks
        ):
            handedness = "Unknown"
            hand_score = 0.0

            if hand_index < len(
                result.handedness
            ):
                categories = result.handedness[
                    hand_index
                ]

                if categories:
                    category = categories[0]

                    handedness = (
                        category.category_name
                        or "Unknown"
                    )

                    hand_score = float(
                        category.score
                    )

            wrist_x = float(
                landmarks[0].x
            )

            detected_hands.append(
                {
                    "original_hand_index": (
                        hand_index
                    ),
                    "landmarks": landmarks,
                    "handedness": handedness,
                    "hand_score": hand_score,
                    "wrist_x": wrist_x,
                }
            )

        # 依手腕畫面位置排序，讓輸出順序較穩定。
        detected_hands.sort(
            key=lambda item: item["wrist_x"]
        )

        for ordered_index, hand_item in (
            enumerate(detected_hands)
        ):
            landmarks = hand_item[
                "landmarks"
            ]

            handedness = hand_item[
                "handedness"
            ]

            hand_score = hand_item[
                "hand_score"
            ]

            original_hand_index = hand_item[
                "original_hand_index"
            ]

            # 使用 handedness 作為主要追蹤 ID。
            # 若 Unknown，加入位置順序避免衝突。
            if handedness == "Unknown":
                tracking_hand_id = (
                    f"Unknown_{ordered_index}"
                )
            else:
                tracking_hand_id = (
                    handedness
                )

            hand_output: dict[str, Any] = {
                "hand_index": (
                    original_hand_index
                ),
                "ordered_index": (
                    ordered_index
                ),
                "hand": handedness,
                "hand_score": hand_score,
                "fingertips": {},
                "landmarks": [],
            }

            # 保存完整 21 點原圖座標。
            for landmark_id, landmark in (
                enumerate(landmarks)
            ):
                raw_x = int(round(
                    landmark.x * frame_width
                ))

                raw_y = int(round(
                    landmark.y * frame_height
                ))

                raw_x = clamp(
                    raw_x,
                    0,
                    frame_width - 1,
                )

                raw_y = clamp(
                    raw_y,
                    0,
                    frame_height - 1,
                )

                hand_output[
                    "landmarks"
                ].append(
                    {
                        "landmark_id": (
                            landmark_id
                        ),
                        "raw_x": raw_x,
                        "raw_y": raw_y,
                        "normalized_x": float(
                            landmark.x
                        ),
                        "normalized_y": float(
                            landmark.y
                        ),
                        "normalized_z": float(
                            landmark.z
                        ),
                    }
                )

            # 保存五個指尖。
            for landmark_id, finger_name in (
                FINGER_TIPS.items()
            ):
                landmark = landmarks[
                    landmark_id
                ]

                normalized_x = float(
                    landmark.x
                )

                normalized_y = float(
                    landmark.y
                )

                normalized_z = float(
                    landmark.z
                )

                raw_x = int(round(
                    normalized_x * frame_width
                ))

                raw_y = int(round(
                    normalized_y * frame_height
                ))

                raw_x = clamp(
                    raw_x,
                    0,
                    frame_width - 1,
                )

                raw_y = clamp(
                    raw_y,
                    0,
                    frame_height - 1,
                )

                force_reject = False

                if finger_name == "thumb":
                    force_reject = (
                        not thumb_tip_is_reasonable(
                            landmarks=landmarks,
                            frame_width=frame_width,
                            frame_height=frame_height,
                        )
                    )

                (
                    stable_x,
                    stable_y,
                    accepted,
                ) = self.stabilizer.update(
                    tracking_hand_id=(
                        tracking_hand_id
                    ),
                    finger_name=finger_name,
                    raw_x=raw_x,
                    raw_y=raw_y,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    force_reject=force_reject,
                )

                hand_output[
                    "fingertips"
                ][finger_name] = {
                    "detected": True,
                    "landmark_id": landmark_id,

                    # MediaPipe 原始原圖座標
                    "raw_x": raw_x,
                    "raw_y": raw_y,

                    # 建議交給琴鍵模組使用
                    "stable_x": stable_x,
                    "stable_y": stable_y,

                    # 本幀是否被穩定器採用
                    "accepted": accepted,

                    "normalized_x": (
                        normalized_x
                    ),
                    "normalized_y": (
                        normalized_y
                    ),
                    "normalized_z": (
                        normalized_z
                    ),
                }

            output["hands"].append(
                hand_output
            )

        return output


# ============================================================
# 輔助函式
# ============================================================

def clamp(
    value: int,
    minimum: int,
    maximum: int,
) -> int:
    return max(
        minimum,
        min(maximum, value),
    )


def thumb_tip_is_reasonable(
    landmarks,
    frame_width: int,
    frame_height: int,
) -> bool:
    """
    檢查拇指第 3、4 點的距離，
    是否相對於手掌寬度合理。
    """

    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]

    index_mcp = landmarks[5]
    little_mcp = landmarks[17]

    thumb_segment = math.hypot(
        (
            thumb_tip.x
            - thumb_ip.x
        ) * frame_width,
        (
            thumb_tip.y
            - thumb_ip.y
        ) * frame_height,
    )

    palm_width = math.hypot(
        (
            index_mcp.x
            - little_mcp.x
        ) * frame_width,
        (
            index_mcp.y
            - little_mcp.y
        ) * frame_height,
    )

    if palm_width <= 1.0:
        return False

    ratio = thumb_segment / palm_width

    return 0.08 <= ratio <= 0.80


def draw_hand_result(
    frame: np.ndarray,
    hand_result: dict[str, Any],
) -> np.ndarray:
    """
    在原始影格副本上畫出結果。

    不會修改傳入琴鍵模組的原始 frame。
    """

    display_frame = frame.copy()

    for hand in hand_result["hands"]:
        landmarks = hand["landmarks"]

        points = [
            (
                int(item["raw_x"]),
                int(item["raw_y"]),
            )
            for item in landmarks
        ]

        # 畫骨架連線
        for start_index, end_index in (
            HAND_CONNECTIONS
        ):
            if (
                start_index < len(points)
                and end_index < len(points)
            ):
                cv2.line(
                    display_frame,
                    points[start_index],
                    points[end_index],
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # 畫 21 個關鍵點
        for point in points:
            cv2.circle(
                display_frame,
                point,
                3,
                (255, 255, 255),
                -1,
                cv2.LINE_AA,
            )

        handedness = hand["hand"]

        for finger_name, finger in (
            hand["fingertips"].items()
        ):
            stable_x = int(
                finger["stable_x"]
            )

            stable_y = int(
                finger["stable_y"]
            )

            accepted = bool(
                finger["accepted"]
            )

            if accepted:
                color = (0, 255, 255)
            else:
                color = (0, 165, 255)

            cv2.circle(
                display_frame,
                (stable_x, stable_y),
                8,
                color,
                -1,
                cv2.LINE_AA,
            )

            label = (
                f"{handedness} "
                f"{finger_name}"
            )

            text_y = stable_y - 12

            if text_y < 20:
                text_y = stable_y + 24

            cv2.putText(
                display_frame,
                label,
                (stable_x + 8, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    frame_index = hand_result[
        "frame_index"
    ]

    timestamp_ms = hand_result[
        "timestamp_ms"
    ]

    cv2.putText(
        display_frame,
        f"Frame: {frame_index}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        display_frame,
        f"Time: {timestamp_ms} ms",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        display_frame,
        (
            f"Hands: "
            f"{len(hand_result['hands'])}"
        ),
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        display_frame,
        COORDINATE_SYSTEM,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return display_frame


def create_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"無法建立輸出影片："
            f"{output_path}"
        )

    return writer


def save_json(
    results: list[dict[str, Any]],
    output_path: Path = OUTPUT_JSON_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(
        "w",
        encoding="utf-8",
    ) as json_file:
        json.dump(
            results,
            json_file,
            ensure_ascii=False,
            indent=2,
        )


def save_csv(
    results: list[dict[str, Any]],
    output_path: Path = OUTPUT_CSV_PATH,
) -> None:
    fieldnames = [
        "source_id",
        "coordinate_system",
        "frame_width",
        "frame_height",
        "frame_index",
        "timestamp_ms",
        "mirrored",
        "rotation",
        "hand",
        "hand_score",
        "finger",
        "landmark_id",
        "detected",
        "raw_x",
        "raw_y",
        "stable_x",
        "stable_y",
        "accepted",
        "normalized_x",
        "normalized_y",
        "normalized_z",
        "pressed",
        "pressure_fsr",
        "pressure_baseline",
        "pressure_delta",
        "pressure_threshold",
        "pressure_calibrated",
    ]

    rows: list[dict[str, Any]] = []

    for frame_result in results:
        common_data = {
            "source_id": frame_result[
                "source_id"
            ],
            "coordinate_system": (
                frame_result[
                    "coordinate_system"
                ]
            ),
            "frame_width": frame_result[
                "frame_width"
            ],
            "frame_height": frame_result[
                "frame_height"
            ],
            "frame_index": frame_result[
                "frame_index"
            ],
            "timestamp_ms": frame_result[
                "timestamp_ms"
            ],
            "mirrored": frame_result[
                "mirrored"
            ],
            "rotation": frame_result[
                "rotation"
            ],
        }

        for hand in frame_result["hands"]:
            for finger_name, finger in (
                hand["fingertips"].items()
            ):
                rows.append(
                    {
                        **common_data,
                        "hand": hand["hand"],
                        "hand_score": (
                            hand["hand_score"]
                        ),
                        "finger": finger_name,
                        "landmark_id": (
                            finger["landmark_id"]
                        ),
                        "detected": (
                            finger["detected"]
                        ),
                        "raw_x": finger["raw_x"],
                        "raw_y": finger["raw_y"],
                        "stable_x": (
                            finger["stable_x"]
                        ),
                        "stable_y": (
                            finger["stable_y"]
                        ),
                        "accepted": (
                            finger["accepted"]
                        ),
                        "normalized_x": (
                            finger[
                                "normalized_x"
                            ]
                        ),
                        "normalized_y": (
                            finger[
                                "normalized_y"
                            ]
                        ),
                        "normalized_z": (
                            finger[
                                "normalized_z"
                            ]
                        ),
                        "pressed": finger.get("pressed", False),
                        "pressure_fsr": finger.get("pressure_fsr"),
                        "pressure_baseline": finger.get("pressure_baseline"),
                        "pressure_delta": finger.get("pressure_delta"),
                        "pressure_threshold": finger.get("pressure_threshold"),
                        "pressure_calibrated": finger.get("pressure_calibrated"),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 輸入來源
# ============================================================

def open_video_source() -> cv2.VideoCapture:
    if not INPUT_VIDEO_PATH.exists():
        raise FileNotFoundError(
            "找不到輸入影片：\n"
            f"{INPUT_VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(
        str(INPUT_VIDEO_PATH)
    )

    if not capture.isOpened():
        raise RuntimeError(
            "無法開啟輸入影片：\n"
            f"{INPUT_VIDEO_PATH}"
        )

    return capture


def open_camera_source() -> cv2.VideoCapture:
    capture = cv2.VideoCapture(
        CAMERA_INDEX
    )

    capture.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH,
    )

    capture.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT,
    )

    capture.set(
        cv2.CAP_PROP_FPS,
        CAMERA_FPS,
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"無法開啟攝影機："
            f"{CAMERA_INDEX}"
        )

    return capture


# ============================================================
# 主程式
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if INPUT_MODE == "video":
        capture = open_video_source()
    elif INPUT_MODE == "camera":
        capture = open_camera_source()
    else:
        raise ValueError(
            "INPUT_MODE 必須是 "
            "'video' 或 'camera'"
        )

    fps = float(
        capture.get(cv2.CAP_PROP_FPS)
    )

    if fps <= 0:
        fps = float(CAMERA_FPS)

    frame_width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    frame_height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if frame_width <= 0 or frame_height <= 0:
        capture.release()

        raise RuntimeError(
            "無法取得影像解析度"
        )

    writer = create_video_writer(
        OUTPUT_VIDEO_PATH,
        fps,
        frame_width,
        frame_height,
    )

    tracker = HandTracker(
        MODEL_PATH
    )

    all_results: list[
        dict[str, Any]
    ] = []

    frame_index = 0
    start_time = time.monotonic()

    print("=" * 60)
    print("開始手部辨識")
    print(f"輸入模式：{INPUT_MODE}")
    print(
        f"原圖解析度："
        f"{frame_width} × {frame_height}"
    )
    print(
        f"共同座標系："
        f"{COORDINATE_SYSTEM}"
    )
    print("按 q 可停止")
    print("=" * 60)

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            # 注意：
            # 不要在這裡加入 cv2.flip、
            # resize、crop 或 rotate。
            #
            # 這張 frame 可同時交給：
            # 1. hand_tracker
            # 2. keyboard_detector

            if INPUT_MODE == "video":
                timestamp_ms = int(round(
                    frame_index
                    * 1000.0
                    / fps
                ))
            else:
                timestamp_ms = int(round(
                    (
                        time.monotonic()
                        - start_time
                    )
                    * 1000.0
                ))

            hand_result = (
                tracker.detect_hands(
                    frame=frame,
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                )
            )

            all_results.append(
                hand_result
            )

            display_frame = (
                draw_hand_result(
                    frame,
                    hand_result,
                )
            )

            writer.write(
                display_frame
            )

            cv2.imshow(
                "Hand Tracking - Camera Raw",
                display_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("使用者停止程式")
                break

            frame_index += 1

    finally:
        capture.release()
        writer.release()
        tracker.close()
        cv2.destroyAllWindows()

    save_json(all_results)
    save_csv(all_results)

    print()
    print("=" * 60)
    print("處理完成")
    print(f"總影格數：{len(all_results)}")
    print(f"結果影片：{OUTPUT_VIDEO_PATH}")
    print(f"JSON：{OUTPUT_JSON_PATH}")
    print(f"CSV：{OUTPUT_CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
