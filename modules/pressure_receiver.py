"""Glove pressure transport, baseline calibration and press detection."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any

PRESSURE_FINGERS = ("thumb", "index", "middle", "ring", "little")


class PressureReceiver:
    """Receive the unchanged Finger_pressure.py UDP JSON protocol."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5005,
        threshold: float = 400.0,
        calibration_samples: int = 20,
    ) -> None:
        self.host = host
        self.port = port
        self.threshold = threshold
        self.calibration_samples = max(1, calibration_samples)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket: socket.socket | None = None
        self._latest: dict[str, dict[str, Any]] = {}
        self._samples: dict[tuple[str, str], list[float]] = {}

    def start(self) -> "PressureReceiver":
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.25)
        sock.bind((self.host, self.port))
        self._socket = sock
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._socket is not None:
            self._socket.close()

    @staticmethod
    def _hand(value: Any) -> str:
        text = str(value or "Unknown").strip().lower()
        return {"left": "Left", "right": "Right"}.get(text, "Unknown")

    def _run(self) -> None:
        assert self._socket is not None
        while not self._stop.is_set():
            try:
                data, _address = self._socket.recvfrom(2048)
                self.update(json.loads(data.decode("utf-8")))
            except socket.timeout:
                continue
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
                continue

    def update(self, message: dict[str, Any]) -> None:
        """Accept one decoded packet; also useful for tests/replayed sensors."""
        hand = self._hand(message.get("hand"))
        values: dict[str, Any] = {
            "received_timestamp_ms": int(round(time.time() * 1000.0)),
            "fingers": {},
        }
        with self._lock:
            for finger in PRESSURE_FINGERS:
                wire_name = "pinky" if finger == "little" else finger
                sensor = message.get(wire_name, {})
                try:
                    fsr = float(sensor.get("fsr"))
                except (AttributeError, TypeError, ValueError):
                    continue
                key = (hand, finger)
                samples = self._samples.setdefault(key, [])
                if len(samples) < self.calibration_samples:
                    samples.append(fsr)
                baseline = sum(samples) / len(samples)
                delta = fsr - baseline
                calibrated = len(samples) >= self.calibration_samples
                values["fingers"][finger] = {
                    "pressure_fsr": fsr,
                    "pressure_baseline": baseline,
                    "pressure_delta": delta,
                    "pressure_threshold": self.threshold,
                    "pressure_calibrated": calibrated,
                    "pressed": calibrated and delta >= self.threshold,
                }
            self._latest[hand] = values

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._latest))


def apply_pressure(
    hand_result: dict[str, Any],
    pressure: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Attach pressure fields to a HandTracker result in-place."""
    pressure = pressure or {}
    for hand_data in hand_result.get("hands", []):
        hand = hand_data.get("hand", "Unknown")
        hand_pressure = pressure.get(hand) or pressure.get("Unknown") or {}
        fingers = hand_pressure.get("fingers", {})
        for finger_name, fingertip in hand_data.get("fingertips", {}).items():
            fingertip.update(fingers.get(finger_name, {}))
            fingertip.setdefault("pressed", False)
    return hand_result
