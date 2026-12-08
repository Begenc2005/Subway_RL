"""Basit OpenCV canlı görüntüleyici (isteğe bağlı; başsız sunucuda kapatılabilir)."""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


class Viewer:
    def __init__(self, title: str = "SubwayRL", scale: int = 3, enabled: bool = True):
        self.enabled = enabled and cv2 is not None
        self.title, self.scale = title, scale
        self.clicks: list[tuple[float, float, int]] = []  # (x, y, buton) normalize
        if self.enabled:
            try:
                cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(title, self._on_mouse)
            except Exception:
                self.enabled = False

    def _on_mouse(self, ev, x, y, flags, param):
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            h, w = self._shape
            self.clicks.append((x / w, y / h, 0 if ev == cv2.EVENT_LBUTTONDOWN else 1))

    def show(self, img_rgb: np.ndarray, lines: list[str] = ()) -> int:
        """Kareyi gösterir, basılan tuşu (yoksa -1) döndürür."""
        if not self.enabled:
            return -1
        im = cv2.resize(img_rgb[:, :, ::-1], None, fx=self.scale, fy=self.scale,
                        interpolation=cv2.INTER_NEAREST)
        self._shape = im.shape[:2]
        im = np.ascontiguousarray(im)
        for i, t in enumerate(lines):
            cv2.putText(im, t, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(im, t, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(self.title, im)
        return cv2.waitKey(1) & 0xFF

    def pop_clicks(self):
        c, self.clicks = self.clicks, []
        return c

    def close(self):
        if self.enabled:
            cv2.destroyWindow(self.title)
