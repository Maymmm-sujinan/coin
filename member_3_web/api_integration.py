"""Run the original FastAPI service with the team's production detector."""

import cv2
import server

from member_1_detection.coin_detection import detect_coins


def detect_team_coins(image_bgr):
    """Adapt the RGB detector's dictionaries to the API's BGR tuple interface."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return [(coin["x"], coin["y"], coin["radius"]) for coin in detect_coins(image_rgb)]


# The original route resolves its detector from the server module at request time.
server.detect_coins = detect_team_coins
app = server.app
