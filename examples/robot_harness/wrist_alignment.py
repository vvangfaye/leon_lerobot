"""Measure how far the gun handle sits from the finger centre line in a wrist frame.

The two fingertips are mirror images about the tool's centre plane, so the midpoint of their inner
corners lies on that plane's image wherever the camera is mounted. The handle's silhouette centre at
the same image row is compared with that midpoint, which needs no camera calibration: only the jaw
opening turns pixels into millimetres at the fingertips' depth.

A negative offset means the handle is closer to the finger on the left of the image. The handle is
lower than the fingertips, so its true offset is larger by the ratio of their distances from the
camera; pass ``handle_depth`` and ``camera_distance`` to apply that.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CENTRE = (200, 460)  # columns searched for the handle between the fingers


@dataclass(frozen=True)
class WristAlignment:
    """Handle position against the finger centre line at the fingertips' image row."""

    tip_row: int
    offset_px: float  # handle centre minus finger centre; negative is towards the left finger
    gap_px: float  # between the fingertips' inner faces
    left_gap_px: float
    right_gap_px: float
    angle_deg: float  # between the finger centre line and the handle centre line
    px_per_m: float

    @property
    def offset_mm(self) -> float:
        """Offset at the fingertips' depth, in millimetres."""
        return self.offset_px / self.px_per_m * 1000.0

    @property
    def handle_width_px(self) -> float:
        """Width of the handle's silhouette between the fingertips."""
        return self.gap_px - self.left_gap_px - self.right_gap_px

    @property
    def both_edges_visible(self) -> bool:
        """True when table shows on both sides of the handle.

        At the grasp height the fingertips are level with the handle and its shadow fills the gap
        to the finger on the far side from the light; the silhouette is then wider than the handle.
        """
        return self.left_gap_px > 4 and self.right_gap_px > 4

    def offset_mm_by_handle(self, handle_width_m: float = 0.04) -> float:
        """Offset in millimetres, scaled by the handle's own width in the same frame.

        This needs no camera distance: the silhouette is as many pixels wide as the handle is
        wide in metres, at the depth the silhouette is seen. Use it where
        ``both_edges_visible`` holds, with the width the jaws close to on the handle.
        """
        return self.offset_px / (self.handle_width_px / handle_width_m) * 1000.0

    def offset_mm_at_depth(self, handle_depth: float, camera_distance: float = 0.2) -> float:
        """Offset of a handle whose axis is ``handle_depth`` metres below the fingertips."""
        return self.offset_mm * (camera_distance + handle_depth) / camera_distance


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for index, value in enumerate(np.r_[mask, False]):
        if value and start is None:
            start = index
        if not value and start is not None:
            runs.append((start, index))
            start = None
    return runs


def row_edges(
    row: np.ndarray, *, threshold: int | None = None, centre: tuple[int, int] = CENTRE, bridge: int = 24
):
    """Inner edge of each finger and both silhouette edges of the handle in one image row.

    The wrist camera exposes for the whole frame, so the handle can be almost black when the gripper
    shadows it. Unless ``threshold`` is given, the row's own Otsu threshold separates the handle and
    the fingers from the table between them.

    A highlight on the handle can split its silhouette into two dark runs. Runs closer than
    ``bridge`` pixels are joined again when the pixels between them are too dark to be table.
    A run that reaches the edge of the searched columns belongs to a finger and is never joined.
    """
    window = np.ascontiguousarray(row[centre[0]:centre[1]]).reshape(1, -1)
    if threshold is None:
        threshold = int(cv2.threshold(window, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    flat = window.ravel()
    runs = _runs(flat < threshold)
    if not runs:
        return None
    start, end = max(runs, key=lambda run: run[1] - run[0])
    if end - start < 20:
        return None
    limit = 0.5 * (threshold + float(flat.max()))
    merged = True
    while merged:
        merged = False
        for a, b in runs:
            if 0 < a - end <= bridge and b < len(flat) and flat[end:a].max() < limit:
                end, merged = b, True
            elif 0 < start - b <= bridge and a > 0 and flat[b:start].max() < limit:
                start, merged = a, True
    left, right = centre[0] + start, centre[0] + end - 1
    left_finger = np.nonzero(row[: left - 3] < threshold)[0]
    right_finger = np.nonzero(row[right + 4:] < threshold)[0]
    if not len(left_finger) or not len(right_finger):
        return None
    return int(left_finger[-1]), int(right + 4 + right_finger[0]), int(left), int(right)


def measure(
    image: np.ndarray,
    jaw: float,
    *,
    tip_row: int | None = None,
    first_row: int = 300,
    threshold: int | None = None,
    centre: tuple[int, int] = CENTRE,
) -> WristAlignment:
    """Measure the handle against the fingers in a 640x480 wrist frame; ``jaw`` is the opening in metres."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    rows = {}
    for y in range(first_row, gray.shape[0]):
        edges = row_edges(gray[y], threshold=threshold, centre=centre)
        if edges is not None:
            rows[y] = edges
    if tip_row is None:
        for y in sorted(rows):
            if all((y + k) in rows for k in range(5)):
                tip_row = y + 3
                break
    if tip_row is None:
        raise ValueError("the fingertips are not visible")
    # The finger pads and the handle are curved, so the offset is read directly in a band of rows at
    # the fingertips. Only the angle between the two centre lines uses a fit over the rows below.
    band = np.array([rows[y] for y in range(tip_row - 2, tip_row + 9) if y in rows], dtype=float)
    if len(band) < 4:
        raise ValueError("the handle is not visible between the fingertips")
    left_finger, right_finger, left_handle, right_handle = band.mean(axis=0)
    below = np.array([y for y in sorted(rows) if tip_row + 8 <= y <= tip_row + 125], dtype=float)
    if len(below) < 6:
        raise ValueError("the handle is not visible between the fingers")
    edges = np.array([rows[int(y)] for y in below], dtype=float)
    finger_slope = np.polyfit(below, 0.5 * (edges[:, 0] + edges[:, 1]), 1)[0]
    handle_slope = np.polyfit(below, 0.5 * (edges[:, 2] + edges[:, 3]), 1)[0]
    gap = right_finger - left_finger
    return WristAlignment(
        tip_row=int(tip_row),
        offset_px=float(0.5 * (left_handle + right_handle) - 0.5 * (left_finger + right_finger)),
        gap_px=float(gap),
        left_gap_px=float(left_handle - left_finger),
        right_gap_px=float(right_finger - right_handle),
        angle_deg=float(np.degrees(np.arctan(handle_slope) - np.arctan(finger_slope))),
        px_per_m=float(gap) / jaw,
    )
