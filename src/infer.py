import cv2
import numpy as np
import torch
from src.unet_data import clean_mask
from pathlib import Path


def dice_iou(pred, true, eps=1e-7):
    """두 이진 마스크의 겹침 정도"""
    inter = (pred & true).sum()
    union = (pred | true).sum()
    return (float(2 * inter / (pred.sum() + true.sum() + eps)),
            float(inter / (union + eps)))


def detected_count(pred, true, min_overlap=0.1):
    """정답 용종 하나하나에 대해 예측이 겹쳤는지 센다 → (찾은 수, 전체 수)"""
    n, lab, _, _ = cv2.connectedComponentsWithStats(true.astype(np.uint8), 8)
    hit = 0
    for i in range(1, n):                       # 0번은 배경
        comp = lab == i
        if (pred & comp).sum() / comp.sum() >= min_overlap:
            hit += 1
    return hit, n - 1


def n_components(mask):
    """예측 덩어리 개수"""
    n, _, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return n - 1


def _load(img):
    """경로를 받으면 읽고, 이미 배열이면 그대로 — 임시 파일 저장을 없앤다"""
    return cv2.imread(str(img)) if isinstance(img, (str, Path)) else img


def yolo_mask(model, img, conf=0.25):
    """YOLO 예측 → 원본 크기의 이진 마스크 (경로·배열 모두 가능)"""
    src = str(img) if isinstance(img, (str, Path)) else img   # ultralytics는 배열도 받음
    r = model.predict(src, conf=conf, verbose=False)[0]
    h, w = r.orig_shape
    out = np.zeros((h, w), bool)
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy():
            out |= cv2.resize(m, (w, h)) > 0.5
    return out


def unet_prob(model, img, size=384, dev="cuda"):
    """U-Net 예측 → 원본 크기의 확률 지도"""
    bgr = _load(img)
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    x = cv2.resize(img_rgb, (size, size)).transpose(2, 0, 1)   # 학습과 동일한 기본 보간
    x = torch.from_numpy(x).float().div(255).unsqueeze(0).to(dev)
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return cv2.resize(p, (w, h))                # 확률 상태로 되돌린 뒤


def fp_components(pred, true):
    """정답과 전혀 안 겹치는 예측 덩어리 개수 = 헛짚기(오탐)"""
    n, lab, _, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), 8)
    return sum(1 for i in range(1, n) if not (true & (lab == i)).any())