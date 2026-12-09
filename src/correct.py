import cv2
import numpy as np
from skimage.exposure import match_histograms


def build_reference(paths, size=256):
    """기준 데이터셋 사진 여러 장을 이어 붙여 '전체 분포 대표 이미지'를 만든다"""
    imgs = [cv2.resize(cv2.imread(str(p)), (size, size)) for p in paths]
    return np.vstack(imgs)          # 세로로 쌓기 — 통계만 쓰므로 모양은 상관없다
    # np.vstack으로 이어 붙이는 이유: match_histograms는 참조 이미지 한 장을 받음.
    # Kvasir 사진 한 장만 쓰면 그 사진이 유난히 밝거나 어두울 때 전체가 휘둘림 >>> 50장을 세로로 이어 붙이면 한 장처럼 생겼지만 분포는 50장 평균이 됨.


def tissue_mask(img, thr=20):
    """검은 테두리를 뺀 조직 영역"""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) >= thr


def ref_stats(ref, thr=20):
    """조직 영역만의 채널별 평균·표준편차"""
    px = ref[tissue_mask(ref, thr)]          # (픽셀수, 3)
    return px.mean(0), px.std(0)


def fix_linear(img, mean, std, thr=15):
    """조직 영역만 보정한다. 검은 테두리는 건드리지 않는다"""
    m = tissue_mask(img, thr)
    out = img.astype(np.float32)
    for c in range(3):
        ch = out[:, :, c]
        cur_m, cur_s = ch[m].mean(), ch[m].std()
        ch[m] = (ch[m] - cur_m) / (cur_s + 1e-6) * std[c] + mean[c]   # ----- 조직 픽셀만 골라 바꾸고 나머지는 원래 값 그대로
    return np.clip(out, 0, 255).astype(np.uint8)


def fix_hist(img, ref):
    """밝기 분포 전체를 기준 이미지에 맞춘다"""
    return match_histograms(img, ref, channel_axis=-1).astype(np.uint8)

