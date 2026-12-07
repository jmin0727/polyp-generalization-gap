import cv2
import numpy as np
from pathlib import Path


def mask_to_polygons(mask_path, min_area_ratio=0.0001):
    """마스크 PNG → 폴리곤 좌표 리스트. 좌표는 0~1로 정규화"""
    m = cv2.imread(str(mask_path), 0)
    h, w = m.shape
    binary = (m > 127).astype(np.uint8)

    # RETR_EXTERNAL = 바깥 테두리만 (용종 안쪽 구멍은 무시)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area_ratio * h * w:   # 잡티 제거
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        if len(pts) > 100:                                # 점이 너무 많으면 솎아냄
            pts = pts[:: len(pts) // 100 + 1]
        if len(pts) < 3:                                  # 삼각형도 안 되면 버림
            continue
        # pts[::len(pts)//100+1] — 테두리 점이 수백 개면 솎아서 100개 정도로 줄임
        pts[:, 0] /= w
        pts[:, 1] /= h
        polys.append(pts.flatten())
    return polys


def write_label(mask_path, out_txt, cls=0):
    """폴리곤을 YOLO 라벨 파일로 저장. 반환값은 저장된 용종 개수"""
    polys = mask_to_polygons(mask_path)
    lines = [f"{cls} " + " ".join(f"{v:.6f}" for v in p) for p in polys]
    Path(out_txt).write_text("\n".join(lines), encoding="utf-8")
    return len(polys)