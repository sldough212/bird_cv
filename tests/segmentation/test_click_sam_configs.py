import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import KeyEvent, MouseEvent

from bird_cv.inference.cages import check_sam2_configs
from bird_cv.segmentation.click_sam_configs import ClickWindow, save_config


def test_clicks_survive_display_scaling_and_reload(tmp_path):
    """Clicks on a scaled-down frame are saved in cage order, full-size pixels."""
    plt.switch_backend("Agg")
    frame_path = tmp_path / "0_cam_55.jpg"
    cv2.imwrite(str(frame_path), np.zeros((1080, 1920, 3), np.uint8))
    prompts = {b: {"points": [], "labels": []} for b in ("L24", "H14")}
    window = ClickWindow(
        [frame_path],
        prompts,
        lambda prompt: np.zeros((1080, 1920), bool),
        lambda prompts, path: {},
        tmp_path / "moved",
    )
    window.fig.set_size_inches(6, 4)
    canvas = window.fig.canvas
    canvas.draw()
    scale = window.axes[0].transData.transform([[0, 0], [1, 0]])
    assert scale[1, 0] - scale[0, 0] < 0.5  # really scaled down

    def click(x, y, button):
        px, py = window.axes[0].transData.transform((x, y))
        event = MouseEvent("button_press_event", canvas, px, py, button)
        canvas.callbacks.process(event.name, event)

    def press(key):
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key)
        )

    press("1")  # H14, clicked first but second in cage order
    click(1800, 1000, 1)
    press("0")
    click(348, 21, 1)
    click(1110, 121, 3)
    click(5, 5, 1)
    press("u")
    press("s")
    assert window.saved
    save_config(tmp_path, "L24,H14", frame_path, prompts)

    check_sam2_configs(tmp_path, ["L24,H14"])
    assert (tmp_path / "frames/L24,H14/cam_55/00001.jpg").is_file()
    saved = json.loads((tmp_path / "configs/L24,H14.json").read_text())
    assert list(saved.items()) == [
        ("L24", {"points": [[348.0, 21.0], [1110.0, 121.0]], "labels": [1, 0]}),
        ("H14", {"points": [[1800.0, 1000.0]], "labels": [1]}),
    ]
