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


def frame_attrs(img_path, mask_path, thr=15):
    """이미지 1장의 분석용 속성. thr 미만은 검은 테두리로 보고 조직 기준 값을 따로 계산"""
    img      = cv2.imread(str(img_path))
    mask_raw = cv2.imread(str(mask_path), 0)
    if img is None or mask_raw is None:
        return None

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (384, 288), interpolation=cv2.INTER_AREA)
    mask  = mask_raw > 127

    tis = gray >= thr                                    # 조직 영역
    tis_small = cv2.resize(tis.astype(np.uint8), (384, 288),
                           interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(tis_small.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lap = cv2.Laplacian(small, cv2.CV_64F)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    min_area = max(10, 0.0001 * mask.size)
    n_polyp  = int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())
    ys, xs = np.nonzero(mask)

    return {
        "h": img.shape[0], "w": img.shape[1],
        "black_ratio":   float((~tis).mean()),              # 검은 테두리 비율 (속성 추가)

        # 전체 기준 (기존 — 비교용으로 유지)
        "area_ratio":    float(mask.mean()),
        "brightness":    float(gray.mean()),
        "contrast":      float(gray.std()),
        "specular":      float((gray > 240).mean()),
        "blur":          float(lap.var()),

        # 조직 기준 (신규)
        "area_ratio_t":  float(mask[tis].mean())        if tis.any() else np.nan,
        "brightness_t":  float(gray[tis].mean())        if tis.any() else np.nan,
        "contrast_t":    float(gray[tis].std())         if tis.any() else np.nan,
        "specular_t":    float((gray[tis] > 240).mean()) if tis.any() else np.nan,
        "blur_t":        float(lap[inner].var())        if inner.any() else np.nan,

        # 테두리와 무관
        "n_polyp":       n_polyp,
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