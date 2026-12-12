import numpy as np

GESTURES = ["fist", "open_palm", "peace", "thumbs_up", "ok", "point"]

def normalize(landmarks, handedness="Right"):
    """21 landmark -> vector 63 số, bất biến theo vị trí/kích thước."""
    pts = np.array([[l.x, l.y, l.z] for l in landmarks], dtype=np.float32)
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    pts /= (scale + 1e-6)
    if handedness == "Left":
        pts[:, 0] *= -1
    return pts.flatten()
