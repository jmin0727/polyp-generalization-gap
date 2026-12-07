import cv2
import numpy as np
import torch
from src.unet_data import clean_mask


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


def yolo_mask(model, img_path, conf=0.25):
    """YOLO 예측 → 원본 크기의 이진 마스크 1장 (여러 용종은 합침)"""
    r = model.predict(str(img_path), conf=conf, verbose=False)[0]
    h, w = r.orig_shape
    out = np.zeros((h, w), bool)
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy():
            out |= cv2.resize(m, (w, h)) > 0.5
    return out


def unet_prob(model, img_path, size=384, dev="cuda"):
    """U-Net 예측 → 원본 크기의 확률 지도 (0~1)"""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    x = cv2.resize(img, (size, size)).transpose(2, 0, 1)
    x = torch.from_numpy(x).float().div(255).unsqueeze(0).to(dev)
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return cv2.resize(p, (w, h))                # 확률 상태로 되돌린 뒤


def fp_components(pred, true):
    """정답과 전혀 안 겹치는 예측 덩어리 개수 = 헛디짚기(오탐)"""
    n, lab, _, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), 8)
    return sum(1 for i in range(1, n) if not (true & (lab == i)).any())