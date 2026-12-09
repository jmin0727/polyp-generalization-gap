import cv2
import numpy as np
from src.infer import yolo_mask, unet_prob


def read_frames(path, crop=None, mask=None):
    """영상을 프레임 하나씩 내보낸다
       crop: (y0, y1, x0, x1) 잘라낼 영역
       mask: [(y0, y1, x0, x1), ...] 검게 덮을 UI 오버레이들"""
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if mask is not None:  # ① 먼저 덮고
                if isinstance(mask, np.ndarray):      # auto_mask가 만든 2차원 마스크
                    fr[mask] = 0
                else:                                  # (y0, y1, x0, x1) 사각형 목록
                    for y0, y1, x0, x1 in mask:
                        fr[y0:y1, x0:x1] = 0
            if crop:  # ② 그다음 자른다
                fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
            yield fr
    finally:
        cap.release()          # 중간에 에러가 나도 영상 파일을 닫는다


def video_flags(path, ymodel, umodel, conf=0.15,
                crop=None, mask=None, dev="cuda", log_every=200):
    """영상 전 프레임 추론 → 프레임별 (검출 여부, 검출 넓이)
       정상 영상에 쓰면 검출된 것은 전부 오탐이다"""
    yf, uf, yn, un = [], [], [], []
    for i, fr in enumerate(read_frames(path, crop, mask), 1):
        yp = yolo_mask(ymodel, fr, conf=conf)
        up = unet_prob(umodel, fr, dev=dev) > 0.5

        yf.append(bool(yp.any())); yn.append(int(yp.sum()))
        uf.append(bool(up.any())); un.append(int(up.sum()))

        if log_every and i % log_every == 0:
            print(f"  {i}프레임")

    return dict(yolo=np.array(yf), unet=np.array(uf),
                yolo_px=np.array(yn), unet_px=np.array(un))

def auto_mask(path, thr=10.0, samples=40, min_hole=5000):
    """영상의 고정 UI 오버레이를 자동으로 찾는다
       조직은 움직이고 UI는 안 움직인다 → 시간축 표준편차로 가른다
       thr      : 이 값보다 변동이 작으면 고정 영역
       min_hole : 고정 영역 안에 뚫린 이 크기 미만의 구멍은 메움 (아이콘·글자)"""
    cap = cv2.VideoCapture(str(path))
    n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    buf = []
    for p in np.linspace(0, n - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(p))
        ok, fr = cap.read()
        if ok:
            buf.append(fr.astype(np.float32))
    cap.release()

    std = np.stack(buf).std(0).max(2)                   # 채널 중 최대 변동
    m   = (std < thr).astype(np.uint8)
    m   = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    nn, lab, st, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), 8)
    for i in range(1, nn):                              # 작은 구멍만 메움
        if st[i, cv2.CC_STAT_AREA] < min_hole:
            m[lab == i] = 1

    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
