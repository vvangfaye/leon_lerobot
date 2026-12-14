"""Offline regression for the physical nozzle direction, independent of live programs."""

import sys
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[1]
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import TOOL_CENTER, flange_pose  # noqa: E402
from head_camera import load  # noqa: E402
from part_spec import VERTICAL_BODY  # noqa: E402


def test_vertical_body_nozzle_projects_down_left_at_ep81_place() -> None:
    # body.ep81.json, last place point, radians. No dependency on the runtime slot.
    q = np.array([0.489442676, 1.072277904, 0.494504124, 0.829153597, -0.647185564, -0.643188715, 1.100028634])
    p, r = flange_pose(q)
    centres = np.asarray(VERTICAL_BODY.spheres)[:, :3]
    # Select by magnitude so reversing the model sign cannot pick the other end.
    nozzle = centres[np.abs(centres[:, 2]).argmax()]
    np.testing.assert_allclose(nozzle, [-0.006, -0.066, 0.059], atol=1e-8)
    np.testing.assert_allclose(centres[:, 2].min(), -0.023, atol=1e-8)
    shoulder = nozzle.copy()
    shoulder[2] = 0
    camera = load()
    delta = camera.project(p + r @ (TOOL_CENTER + nozzle)) - camera.project(p + r @ (TOOL_CENTER + shoulder))
    assert delta[0] < 0 and delta[1] > 0
