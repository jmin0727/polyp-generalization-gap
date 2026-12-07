import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIZE = 384


def clean_mask(m, min_area=10):
    """1픽셀 잡티 제거 — YOLO 라벨과 같은 기준으로 맞춘다"""
    binary = (m > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, n):                                  # 0번은 배경
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


class PolypSet(Dataset):
    """(이미지경로, 마스크경로) 목록을 받아 학습용 텐서로 바꿔주는 상자"""

    def __init__(self, pairs, aug=None):
        self.pairs, self.aug = pairs, aug

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        msk = clean_mask(cv2.imread(str(mp), 0))

        img = cv2.resize(img, (SIZE, SIZE))
        msk = cv2.resize(msk, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        if self.aug:
            a = self.aug(image=img, mask=msk)
            img, msk = a["image"], a["mask"]

        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255   # HWC → CHW, 0~1
        msk = torch.from_numpy(msk).float().unsqueeze(0)               # 채널 축 추가
        return img, msk