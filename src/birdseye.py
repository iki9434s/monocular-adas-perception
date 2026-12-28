"""Bird's-eye view: the scene from above, driving to the right."""
import cv2
import numpy as np

BACKGROUND, GRID, TEXT = (25, 25, 25), (60, 60, 60), (170, 170, 170)
LIDAR = (255, 255, 255)


class BirdsEye:
    def __init__(self, width, height, max_forward=80.0, path_half_width=1.5):
        self.width, self.height, self.max_forward = width, height, max_forward
        self.scale = width / max_forward  # pixels per metre, same in both directions
        self.path_half_width = path_half_width

    def pixel(self, forward, lateral):
        """Metres ahead and metres to the right -> pixel. Right of the car is down."""
        return int(round(forward * self.scale)), int(round(self.height / 2 + lateral * self.scale))

    def in_path(self, lateral):
        """True inside the strip straight ahead of the car. Ignores road curvature."""
        return abs(lateral) <= self.path_half_width

    def draw(self, objects):
        """objects: (camera forward, camera lateral, LiDAR forward or None, LiDAR lateral, colour)."""
        view = np.full((self.height, self.width, 3), BACKGROUND, np.uint8)
        top, bottom = (self.pixel(0, side * self.path_half_width)[1] for side in (-1, 1))
        cv2.rectangle(view, (0, top), (self.width, bottom), (45, 45, 45), -1)
        for metres in range(10, int(self.max_forward), 10):
            x, _ = self.pixel(metres, 0)
            cv2.line(view, (x, 0), (x, self.height), GRID, 1)
            put_text(view, f"{metres} m", (x + 4, self.height - 8), TEXT)
        for forward, lateral, lidar, lidar_lateral, colour in objects:
            point = self.pixel(forward, lateral)
            if lidar is not None:
                reference = self.pixel(lidar, lidar_lateral)
                cv2.line(view, reference, point, TEXT, 1, cv2.LINE_AA)
                cv2.circle(view, reference, 7, LIDAR, 1, cv2.LINE_AA)
            cv2.circle(view, point, 5, colour, -1, cv2.LINE_AA)
        return view


def put_text(image, text, origin, colour, size=0.45):
    """Text with a dark outline, readable on any background."""
    x, y = origin
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.putText(image, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
