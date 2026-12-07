import cv2
import numpy as np
import pandas as pd


def _edge_strength(gray, mask):
    """마스크 경계 위의 그래디언트 평균 — 경계가 뚜렷할수록 큼"""
    m = mask.astype(np.uint8)
    border = cv2.dilate(m, None) - cv2.erode(m, None)   # 경계 1픽셀 띠
    if border.sum() == 0:
        return np.nan
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.hypot(gx, gy)[border > 0].mean())


def frame_attrs(img_path, mask_path):
    """이미지 1장의 분석용 속성을 dict로 반환. 읽기 실패면 None"""
    img      = cv2.imread(str(img_path))
    mask_raw = cv2.imread(str(mask_path), 0)
    if img is None or mask_raw is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (384, 288), interpolation=cv2.INTER_AREA)
    mask   = mask_raw > 127
    # connectedComponentsWithStats :: 덩어리마다 넓이까지 리턴
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    min_area = max(10, 0.0001 * mask.size)  # 압축 잡티 제거 기준
    n_polyp = int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())  # [1:] = 배경 제외
    ys, xs = np.nonzero(mask)

    return {
        "h": img.shape[0], "w": img.shape[1],
        "area_ratio":    float(mask.mean()),                       # 용종 크기
        "n_polyp":       n_polyp,
        "brightness":    float(gray.mean()),
        "contrast":      float(gray.std()),
        "specular":      float((gray > 240).mean()),               # 빛 반사
        "blur":          float(cv2.Laplacian(small, cv2.CV_64F).var()),   # gray → small
        "cx":            float(xs.mean() / img.shape[1]) if len(xs) else np.nan,
        "cy":            float(ys.mean() / img.shape[0]) if len(ys) else np.nan,
        "edge_strength": _edge_strength(gray, mask),
    }


def build_table(pairs):
    """pairs: [(dataset, img_path, mask_path), ...] -> (DataFrame, 실패 목록)"""
    rows, failed = [], []
    for ds, ip, mp in pairs:
        r = frame_attrs(ip, mp)
        if r is None:
            failed.append(str(ip))
            continue
        r.update(dataset=ds, stem=ip.stem, img=str(ip), mask=str(mp))
        rows.append(r)
    return pd.DataFrame(rows), failed