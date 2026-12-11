# 용종 검출 AI의 병원 간 격차 — 원인 분해와 개입 검증

노르웨이 병원 사진으로 학습한 용종 분할 모델을 **스페인 병원 사진**으로 시험해,
성능 격차가 **얼마나 / 왜** 생기는지 측정하고 분해한 프로젝트.

> **성능 향상 목적이 아님.** 격차의 원인을 숫자로 짚고, 그 원인을 겨냥한 개입을 검증함.
> **연구·학습 목적 — 임상 사용 불가.** 의료기기가 아니며 임상 검증을 거치지 않음.

---

## 한 장 요약

| | 베이스라인 | 최종 | |
| --- | --- | --- | --- |
| CVC Dice | 0.7591 | **0.8179** | +7.7% |
| CVC 완전실패 | 12.9% | **7.4%** | −43% |
| 검출률 격차 | 0.0841 | **0.0566** | −33% |
| 영상 분당 오탐 | 56.2회 | **24.2회** | −57% |
| 영상 끊김 | 29회 | **10회** | −66% |

**다섯 축이 동시에 개선됨.** 하나만 좋아졌다면 다른 것을 희생한 것임.

```
학습  Kvasir-SEG (노르웨이)  800장          시험  CVC-ClinicDB (스페인)  612장
모델  YOLOv8n-seg + U-Net(resnet34)        시연  Flask 3탭 · 영상 25fps 실시간
```

### 검출 시연

![검출 시연](docs/demo.gif)

> 용종 영상 실시간 검출 — `conf 0.25 / N 2 / hold 2`

![업로드 추론](docs/screenshot_demo.png)

> 같은 사진에 두 모델을 겹쳐 표시 — <span style="color:#00c85a">■</span> YOLOv8n &nbsp; <span style="color:#00dcff">■</span> U-Net.
> U-Net이 경계를 더 넓게 잡고, YOLO가 더 조이게 잡음.

![성능 요약](docs/screenshot_results.png)

---

## 문제

병원이 바뀔 때 생기는 성능 격차가 **얼마이고 무엇 때문인지** 분석함.

```
Dice만 보면    0.8169 → 0.7591   "6% 떨어졌네, 괜찮은데?"
분해해보면     격차의 119%가 "아예 못 찾는 것"
               → 떨어진 건 테두리 정확도가 아니라 놓치는 횟수
```

용종을 70% 칠하느냐 85% 칠하느냐는 임상적으로 거의 의미가 없음. **못 찾은 건 치명적임.**
평균 지표 하나만 보면 이 차이가 가려짐.

---

## 핵심 발견

### 1. 격차의 정체는 "못 찾는 것"이다

격차를 두 조각으로 분해함.

```
전체 격차 = (완전실패가 늘어난 몫) + (찾았을 때 칠하기 품질이 떨어진 몫)
```

| 모델 | 전체 격차 | 완전실패 증가 | 칠하기 저하 |
| --- | --- | --- | --- |
| YOLOv8n-seg | 0.0578 | **+0.0689 (119%)** | −0.0112 (−19%) |
| U-Net | 0.0767 | +0.0412 (54%) | +0.0354 (46%) |

YOLO는 **칠하기 품질이 오히려 CVC에서 더 좋음**(0.8716 vs 0.8599).
이 한 줄이 이후 모든 개입의 방향을 정함 — "찾게 만드는" 쪽.

### 2. 완전실패는 두 종류이고, 대응이 반대다

**Dice=0은 "예측이 없다"가 아니라 "겹침이 없다"는 뜻임.**

| 종류 | 건수 | 밝기 | 선명도 | 크기 | 대응 |
| --- | --- | --- | --- | --- | --- |
| CVC 전체 | 612 | 95.2 | 139.2 | 0.088 | |
| **미검출** | 49 | 93.8 (−1%) | **114.4 (−18%)** | **0.070 (−20%)** | conf를 낮추면 개선 |
| **엉뚱한 곳** | 6 | **119.7 (+26%)** | 132.4 | **0.025 (−72%)** | conf를 낮추면 **악화** |

합쳐서 "완전실패 9%"로 두면 이 차이가 안 보임.

### 3. 지표 하나만 보면 반대 결론에 도달한다

영상 깜빡임을 줄이는 hold 필터를 쓸 때:

```
분당 오탐       27.5 → 14.8   (−46%)   좋아 보임
오탐 화면시간    0.048 → 0.201 (+319%)  실제로는 4배 나빠짐
```

hold가 **떨어져 있던 오탐 두 개를 하나로 이어 붙여서** 횟수만 줄어든 것.
`분당 오탐`만 봤다면 가장 나쁜 설정을 골랐을 것임.

---

## 데이터

| 데이터셋 | 용도 | 장수 | 출처 | 라이선스 |
| --- | --- | --- | --- | --- |
| **Kvasir-SEG** | 학습 800 / val 200 | 1,000 | [datasets.simula.no](https://datasets.simula.no/kvasir-seg/) | 연구·교육용 |
| **CVC-ClinicDB** | 시험 | 612 | [HF: berkaytrhn/cvc-clinicdb](https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb) | 연구용 |
| **Hyper-Kvasir (video)** | 오탐 측정·시연 | 9개 영상 | [OSF](https://osf.io/mh9sj/files/osfstorage) | CC BY 4.0 |

```
data/
├── kvasir-seg/{images,masks}/
├── CVC-ClinicDB/{Original,Ground Truth}/
└── videos/*.avi
```

**학습과 시험을 서로 다른 나라로 분리함.**  
CVC는 **학습·검증·조기종료 어디에도 쓰지 않음.**

---

## 방법

### 모델 — 왜 이 크기, 왜 두 개인가

| 모델 | 파라미터 | 추론 | 실측 fps | 특징 |
| --- | --- | --- | --- | --- |
| **YOLOv8n-seg** | 3.4M | **7.1ms** | **85** | 채택 — 가볍고, 실패 사례가 충분히 나와 분석 대상이 됨 |
| YOLOv8s-seg | 11.8M | 9.3ms | 72 | 학습해 비교 — 더 찾지만 더 헛짚음 |
| YOLOv8m-seg | 27.3M | 17.7ms | 45 | 미학습 — 학습 5배, 1,000장에 과함 |
| YOLOv8l-seg | 46.0M | 27.4ms | 31 | 미학습 — 예산의 77%를 추론에 씀 |

> RTX 3060 · CVC 실사진 50회 평균. 처리 비용 4.6ms 포함 시 **넷 다 25fps를 넘음.**

**n vs s — 같은 조건 학습 비교**

| CVC | YOLOv8n | YOLOv8s | |
| --- | --- | --- | --- |
| Dice | 0.8112 | 0.8140 | 차이 없음 |
| 완전실패 | 8.99% | **7.52%** | s가 −16% |
| 검출률 | 0.8854 | **0.9009** | s가 +1.55%p |
| **헛짚기** | **0.0719** | 0.1095 | **n이 −34%** |

```
s = 더 과감함   찾기 +1.5%p,  완전실패 −16%   /   대가로 헛짚기 +52%
```

모델을 키운 효과는 "구별을 잘하게"가 아니라 **"문턱을 낮추게"** 하는 것에 가까움. 
conf를 낮추거나 밝기 보정을 걸었을 때와 같은 맞교환.
시연의 병목이 오탐이고 Q5 전체가 오탐을 줄이는 작업이었으므로 **n을 유지함.**

**두 아키텍처**

| 모델 | 파라미터 | Kvasir Dice | CVC Dice | CVC 완전실패 | 추론 | 실측 fps | 역할 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net (resnet34) | 24.4M | **0.8767** | **0.8000** | **4.9%** | 9.1ms | 73 | 업로드 추론 |
| YOLOv8n-seg | 3.4M | 0.8169 | 0.7591 | 12.9% | **7.1ms** | **85** | **영상 실시간** |

> *Training: Kvasir-SEG — Test: CVC-ClinicDB* (개입 전 베이스라인)

- **두 개를 쓴 이유** — 구조가 다른 두 모델이 같은 실패를 보이면 **모델이 아니라 데이터 구조 문제**
- **nano를 쓴 이유** — 큰 모델은 잘 맞혀버려 **분석할 실패 사례가 안 나옴**
- **영상에 YOLO를 쓴 이유** — U-Net도 **73fps로 실시간이 가능**하며, YOLO가 2ms(예산의 6%) 빠른 정도의 차이.
  영상 설정(conf·N·hold)과 개입② 재학습을 YOLO 기준으로 측정했기 때문이며, **U-Net 기준 재측정은 향후 과제**

학습 직후엔 YOLO(mAP50 0.92)가 U-Net(Dice 0.87)보다 좋아 보였으나,
**같은 지표로 다시 재니 U-Net이 양쪽에서 높았음.** 다른 지표로 잰 숫자는 비교할 수 없음.

### 최종 모델 명세

```
- 모델 : YOLOv8n-seg (개입② 강건 재학습)
- 작업 유형 : Instance Segmentation       - 클래스 : nc:1 [ 0: polyp ]
- Box  mAP@50 : 94.82%   mAP@50-95 : 73.84%   P : 90.30%   R : 87.78%
- Mask mAP@50 : 94.42%   mAP@50-95 : 72.60%   P : 90.78%   R : 88.25%
- Inferencetime : 7.1ms (사진 한 장당) · 영상 25fps 실시간
```
*Kvasir val 200장 기준. 베이스라인 Box mAP@50 92.22% → 개입② 후 94.82% (+2.6%p)*

### 개입

```
개입①   어두운 CVC 사진  →  [밝게 보정]  →  모델(그대로)      입력을 모델에 맞춤
개입②   어두운 CVC 사진  →  모델(밝기 변화를 겪으며 학습)     모델을 입력에 맞춤
```

| 조건 | Kvasir Dice | CVC Dice | 검출률 격차 | CVC 완전실패 | CVC 헛짚기 |
| --- | --- | --- | --- | --- | --- |
| 베이스라인 | 0.8169 | 0.7591 | 0.0841 | 12.91% | 0.2124 |
| ① 밝기 보정 | 0.8069 | 0.7392 | 0.0608 | 11.11% | 0.3366 |
| ② 강건 재학습 | 0.8623 | 0.8112 | 0.0768 | 8.99% | **0.0719** |
| **①+② (채택)** | **0.8558** | **0.8179** | **0.0566** | **7.35%** | 0.1176 |

```
① = 격차 전용   실력을 깎고 두 병원을 가깝게
② = 실력 전용   두 병원을 같이 들어올림
       ↓  고치는 축이 달라 겹치지 않고 더해짐
```

**더 키우기보다 검증이 중요했던 사례** — `epochs=100`으로 늘렸더니 오히려 나빠짐
(mAP50(M) 0.9442 → 0.9185). 원인은 **학습률 스케줄**: `epochs`는 학습 길이이자
*학습률을 어느 속도로 0까지 내릴지*를 같이 정하는 값이라, 100에폭은 조기종료로
마지막 미세조정(annealing) 구간을 밟지 못함.

### 영상 — 라벨 없이 오탐 재기

**용종이 없는 정상 영상**을 재생해 검출된 것을 전부 오탐으로 셈. 라벨링 비용 0.

| 필터 | 역할 |
| --- | --- |
| **N 필터** | 연속 N프레임 검출돼야 표시 — *시작 조건* |
| **hold 필터** | 끊겨도 k프레임 더 유지 — *종료 조건* (CADe 제품의 이력현상) |

```
최종 설정    모델 yolov8n_seg_aug   conf 0.25   N 2   hold 2
```

---

## 재현하기

### 1. 설치

```bash
git clone https://github.com/jmin0727/polyp-generalization-gap.git
cd polyp-generalization-gap
pip install -r requirements.txt
```

주요 패키지: `torch` `ultralytics` `segmentation-models-pytorch` `opencv-python` `flask` `pandas` `scipy` `scikit-image`

### 2. 데이터 준비

위 **데이터** 링크 접속 및 다운로드 후 `data/` 아래 구조대로 배치.
영상은 OSF에서 `labeled-videos/lower-gi-tract/` 아래 9개만 개별 다운로드.

### 3. 노트북 순서대로 실행

| 노트북 | 하는 일 | 산출물 |
| --- | --- | --- |
| `01_attrs` | 사진별 속성 15종 수치화 | `frames.csv` |
| `02_eda` | **Q1** 두 병원 차이 | `q1_comparison.csv` `bins_t.json` |
| `03_labels` | 마스크 → YOLO 폴리곤 | `data/yolo/` |
| `04_train_yolo` | YOLO 학습 (5분, RTX 3060) | `runs/yolov8n_seg/` |
| `05_train_unet` | U-Net 학습 | `runs/unet/best.pt` |
| `06_predict` | 두 모델 예측·성능 | `results.csv` |
| `07_analysis` | **Q2 Q3** 실패 조건·격차 분해 | `q2_by_attribute.png` |
| `08_threshold` | **Q4** 임계값 스윕 | `q4_sweep.csv` |
| `09_sequence` | **Q5** 영상 오탐·필터 | `q5_falsealarm2.csv` `hold_sweep.csv` |
| `10_intervention` | 개입 ①② | `intervention2.csv` `kv_ref.json` |

> 가중치(`*.pt`)는 노트북 `04`·`05`실행 시 복원됨.

### 4. 시연 화면 실행

```bash
cd app
python app.py          # http://127.0.0.1:5000
```

| 탭 | 내용 |
| --- | --- |
| ① 성능 비교 | 최종 설정 · 개입별 성능 · 영상 오탐 · hold 선정 |
| ② 실패 사례 | 필터 동작 · 완전실패 두 종류 · 오탐 원인 · 한계 |
| ③ 검출 시연 | 이미지 업로드(YOLO+U-Net 동시) · 영상 실시간 |

`demo_images/`에 시연용 이미지가 준비돼 있음.

---

## 저장소 구조

```
├── notebooks/        00_프로젝트정리 (전체 흐름·용어·트러블슈팅) + 01~10 분석
├── src/
│   ├── attrs.py      사진 → 속성 15종
│   ├── labels.py     마스크 → YOLO 폴리곤
│   ├── infer.py      Dice/IoU, 검출 수, 오탐 덩어리, 모델별 추론
│   ├── unet_data.py  U-Net Dataset
│   ├── correct.py    조직 기준 밝기 보정 (개입①)
│   ├── temporal.py   N 필터 · hold 필터
│   └── video.py      프레임 읽기 · UI 마스크 자동 검출(auto_mask)
├── app/              Flask 시연 화면
├── outputs/          측정 결과 CSV·그림 (가중치 제외)
├── docs/             시연 스크린샷 · GIF
└── demo_images/      시연용 이미지
```

---

## 한계

```
엉뚱한 곳 6건 표본          방향은 뚜렷하나 수치는 흔들림
용종 영상 1개 기준          일반화 근거로 약함
기구 등장 영상으로 미측정    실제 시술 중 오탐은 측정 범위 밖
용종 영상에 정답 마스크 없음  Dice 측정 불가 — 붙는가/끊기는가만 측정
U-Net 재학습 미실시         구조가 달라도 같은 결론인지 미검증
seed 1회                   run 간 변동과 분리 불가
```

**Kvasir는 조기 종료 판단에 썼으므로 깨끗한 시험지가 아님.
한 번도 쓰이지 않은 값은 CVC 숫자뿐임.**

### 세 가지 간극 중 하나만 다뤘음

```
간극 ①  병원 간        Kvasir → CVC        ← 이 프로젝트
간극 ②  사진 → 영상     모션블러·과노출·거품   발견만 함
간극 ③  관찰 → 시술     기구·출혈·연기        발견만 함 — 실무에선 가장 치명적
```

---

## 향후 과제

1. 기구를 별도 클래스로 추가 학습 (negative sample 포함)
2. U-Net도 강건 재학습해 같은 결론이 나오는지 확인
3. seed를 바꿔 3회 반복, 변동폭 측정
4. U-Net으로 영상 파이프라인 재측정 — 속도는 가능하므로(73fps) conf 대응 축만 정하면 됨
5. 위치 안정성 조건 추가 — 덩어리가 안 움직이면 기구 의심

---

## 인용

```bibtex
@inproceedings{jha2020kvasir,
  title={Kvasir-SEG: A segmented polyp dataset},
  author={Jha, Debesh and Smedsrud, Pia H and Riegler, Michael A and others},
  booktitle={International Conference on Multimedia Modeling}, year={2020}
}
@article{bernal2015wm,
  title={WM-DOVA maps for accurate polyp highlighting in colonoscopy},
  author={Bernal, Jorge and S{\'a}nchez, F Javier and Fern{\'a}ndez-Esparrach, Gloria and others},
  journal={Computerized Medical Imaging and Graphics}, year={2015}
}
@article{borgli2020hyperkvasir,
  title={HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy},
  author={Borgli, Hanna and Thambawita, Vajira and Smedsrud, Pia H and others},
  journal={Scientific Data}, year={2020}
}
```

---

## 라이선스

코드는 MIT. **데이터셋은 각 출처의 라이선스를 따름** — 연구·교육 목적에 한함.

