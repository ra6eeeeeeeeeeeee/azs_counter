"""Разметка зоны АЗС мышкой.

  python tools/roi_picker.py results/komsomolskaya_frame.jpg

ЛКМ — добавить точку, ПКМ или Backspace — убрать последнюю,
Enter — вывести зону для cameras.yaml, Esc — выйти.
Нужен opencv-python с GUI (не headless).
"""
import sys

import cv2

points: list[tuple[int, int]] = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and points:
        points.pop()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Не читается: {sys.argv[1]}")
    h, w = img.shape[:2]
    win = "ROI: ЛКМ точка, ПКМ отмена, Enter готово"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = img.copy()
        for p in points:
            cv2.circle(view, p, 5, (0, 215, 255), -1)
        if len(points) > 1:
            import numpy as np
            cv2.polylines(view, [np.array(points)], len(points) > 2, (0, 215, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        if key == 8 and points:
            points.pop()
        if key == 13 and len(points) >= 3:
            rel = [[round(x / w, 4), round(y / h, 4)] for x, y in points]
            print("    roi: " + str(rel))
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
