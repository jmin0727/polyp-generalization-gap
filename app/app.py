import sys, json, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
import segmentation_models_pytorch as smp
from flask import Flask, render_template, request, Response, jsonify, send_file
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.infer import yolo_mask, unet_prob
from src.correct import fix_linear
from src.video import read_frames, auto_mask

CONF, N_BEST, K_HOLD, THR = 0.25, 2, 2, 15      # Q5에서 확정한 시연 설정
WEIGHTS = ROOT / "outputs/runs/yolov8n_seg_aug/weights/best.pt"
VID     = ROOT / "data/videos"
OUT     = ROOT / "outputs"
GREEN   = (0, 200, 90)                          # CADe 관례 — 녹색 (YOLO)
CYAN    = (255, 220, 0)                         # U-Net
DEV     = "cuda" if torch.cuda.is_available() else "cpu"

VIDEOS = {
    "용종 영상 (4개, 24초)": ("ced5f4a7-a68a-4133-be88-2f1f6dd1ea1b", None),
    "정상 영상 (39초)":      ("26d1b304-9aaa-4eb2-9eb5-2000cf259577", (20, 540, 40, 680)),
            }

app = Flask(__name__)

def need(path, how):
    """없으면 무엇을 해야 하는지 알려주고 멈춘다"""
    if not Path(path).exists():
        sys.exit(f"\n[없음] {path}\n  → {how}\n")

need(WEIGHTS,                    "notebooks/10_intervention.ipynb 의 개입② 재학습 셀을 실행하세요")
need(ROOT / "outputs/runs/unet/best.pt", "notebooks/05_train_unet.ipynb 를 실행하세요")
for _n, _ in VIDEOS.values():
    need(VID / f"{_n}.avi",      "README 의 데이터 준비 항목을 참고해 OSF 에서 영상을 받으세요")

print("모델 로딩 중...")
MODEL = YOLO(str(WEIGHTS))
MODEL.predict(np.zeros((520, 640, 3), np.uint8), verbose=False)   # 예열
UNET = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
UNET.load_state_dict(torch.load(ROOT / "outputs/runs/unet/best.pt", map_location=DEV))
UNET = UNET.to(DEV).eval()
unet_prob(UNET, np.zeros((520, 640, 3), np.uint8), dev=DEV)      # 예열

ref = json.load(open(OUT / "kv_ref.json"))
KV_MEAN, KV_STD = np.array(ref["mean"]), np.array(ref["std"])
MASKS = {}                                      # 영상별 UI 오버레이 자동 마스크
for _n, _c in VIDEOS.values():
    _f = OUT / f"automask_{_n[:8]}.npy"
    if _f.exists():
        MASKS[_n] = np.load(_f)                 # 두 번째 실행부터는 바로 로드
    else:
        MASKS[_n] = auto_mask(VID / f"{_n}.avi")
        np.save(_f, MASKS[_n])
    print(f"  마스크 {_n[:8]}  {MASKS[_n].mean():.1%}")

print("준비 완료 →  http://127.0.0.1:5000")


def draw(img, mask, color=GREEN):
    """검출 영역에 윤곽선"""
    out = img.copy()
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, c, -1, color, 3)
    return out


def perf_table():
    """탭① — 개입 비교표"""
    try:
        p = pd.read_csv(OUT / "intervention2.csv").pivot(index="조건", columns="dataset")
        g = pd.DataFrame({
            "kvasir Dice":  p[("dice", "kvasir")],
            "cvc Dice":     p[("dice", "cvc")],
            "검출률 격차":   p[("검출률", "kvasir")] - p[("검출률", "cvc")],
            "cvc 완전실패":  p[("완전실패", "cvc")],
            "cvc 헛짚기":  p[("헛짚기", "cvc")],
        }).loc[["베이스라인", "① 밝기보정", "② 강건재학습", "①+②"]].round(4)
        return g.reset_index().to_html(index=False, classes="tbl", border=0)
    except Exception as e:
        return f"<p class='muted'>intervention2.csv 없음 ({e})</p>"


def fp_table():
    """탭① — 영상 오탐표"""
    try:
        f = pd.read_csv(OUT / "q5_falsealarm2.csv")
        t = f.groupby(["모델", "conf", "N"]).분당오탐.mean().round(1).unstack("N")
        t.columns = [f"N={c}" for c in t.columns]        # 1,2,3 → N=1,N=2,N=3
        return t.reset_index().to_html(index=False, classes="tbl", border=0)
    except Exception as e:
        return f"<p class='muted'>q5_falsealarm2.csv 없음 ({e})</p>"


def hold_table():
    """탭① — hold 선정 표"""
    try:
        h = pd.read_csv(OUT / "hold_sweep.csv", index_col=0)
        h = h[["끊김", "표시비율", "분당오탐", "오탐표시비율"]]
        h.columns = ["용종 끊김", "용종 표시비율", "정상 분당오탐", "정상 오탐표시비율"]
        return h.reset_index().rename(columns={"k": "hold k"}).to_html(
            index=False, classes="tbl", border=0)
    except Exception as e:
        return f"<p class='muted'>hold_sweep.csv 없음 ({e})</p>"


@app.route("/")
def index():
    return render_template("index.html", conf=CONF, n=N_BEST, k=K_HOLD,
                           videos=list(VIDEOS), perf=perf_table(),
                           fp=fp_table(), hold=hold_table())


@app.route("/health")
def health():
    return jsonify(ok=True, weights=WEIGHTS.name, conf=CONF, n=N_BEST, k=K_HOLD)


@app.route("/fig/<name>")
def fig(name):
    return send_file(OUT / name)


ALLOWED  = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MAX_SIZE = 20 * 1024 * 1024                     # 20MB


def clamp_conf(v):
    """conf 를 0.01~0.95 로 묶는다. 숫자가 아니면 기본값"""
    try:
        return min(max(float(v), 0.01), 0.95)
    except (TypeError, ValueError):
        return CONF


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("image")
    if f is None or Path(f.filename or "").suffix.lower() not in ALLOWED:
        return jsonify(error="이미지 파일만 올려주세요 (png · jpg · bmp · webp · tif)"), 400

    buf = f.read()
    if len(buf) > MAX_SIZE:
        return jsonify(error=f"{len(buf)/1e6:.0f}MB — 20MB 이하만 가능합니다"), 400

    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="이미지를 읽을 수 없습니다 (파일이 손상되었거나 지원하지 않는 형식)"), 400

    conf = clamp_conf(request.form.get("conf"))
    if request.form.get("fix") == "1":
        img = fix_linear(img, KV_MEAN, KV_STD, thr=THR)
    out = img.copy()
    if request.form.get("yolo", "1") == "1":
        out = draw(out, yolo_mask(MODEL, img, conf=conf), GREEN)
    if request.form.get("unet", "1") == "1":
        out = draw(out, unet_prob(UNET, img, dev=DEV) > 0.5, CYAN)   # U-Net은 0.5 고정
    ok, png = cv2.imencode(".png", out)
    return Response(png.tobytes(), mimetype="image/png")


def gen(label, conf, n, k, fps=25.0):
    """한 프레임씩 읽고 추론해서 바로 내보낸다 (render()와 같은 구조)
       n: 연속 n프레임이어야 켠다    k: 끊겨도 k프레임 더 유지한다
       fps: 실제 재생 속도. 추론이 더 빠르면 그만큼 대기한다"""
    name, crop = VIDEOS[label]
    run, left, last, t0 = 0, 0, None, time.time()
    for i, fr in enumerate(read_frames(VID / f"{name}.avi", crop, MASKS[name])):
        m   = yolo_mask(MODEL, fr, conf=conf)
        run = run + 1 if m.any() else 0          # 연속 검출 누적

        if run >= n:
            left, last = k, m                    # 검출 중 — 카운터 채우고 마스크 기억
            fr = draw(fr, m)
        elif left > 0 and last is not None:
            left -= 1                            # 유지 중 — 마지막 윤곽을 그대로
            fr = draw(fr, last)

        ok, jpg = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"

        wait = t0 + (i + 1) / fps - time.time()  # 다음 프레임까지 남은 시간
        if wait > 0:
            time.sleep(wait)


@app.route("/stream")
def stream():
    label = request.args.get("v")
    if label not in VIDEOS:
        return "unknown video", 404
    def as_int(v, default, lo, hi):
        try:
            return min(max(int(v), lo), hi)
        except (TypeError, ValueError):
            return default

    return Response(gen(label, clamp_conf(request.args.get("conf")),
                        as_int(request.args.get("n"), N_BEST, 1, 10),
                        as_int(request.args.get("k"), K_HOLD, 0, 30)),
                    mimetype="multipart/x-mixed-replace; boundary=f")


if __name__ == "__main__":
    app.run(port=5000, debug=False, threaded=True)
