import numpy as np


def temporal_filter(flags, n):
    """연속 n프레임 검출돼야 표시. flags: 프레임별 검출 여부(bool 배열)"""
    out, run = np.zeros(len(flags), dtype=bool), 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0      # 연속 검출 횟수 누적, 끊기면 0
        out[i] = run >= n              # n번 이상이면 화면에 표시
    return out


def continuity_stats(flags):
    """깜빡임 지표 — 검출이 끊긴 횟수와 첫 검출까지 걸린 프레임"""
    f = np.asarray(flags, dtype=bool)
    breaks = int(np.sum(f[:-1] & ~f[1:]))            # 1→0 전환 횟수 == 끊김 횟수
    first  = int(np.argmax(f)) if f.any() else -1    # 첫 검출 위치 (np.argmax(f) == 첫 번째 True 위치 리턴 == 검출 지연)
    return dict(검출률=float(f.mean()), 끊김=breaks, 첫검출=first)

def hold_filter(flags, n, k):
    """n프레임 연속 검출되면 켜고, 검출이 끊겨도 k프레임 더 유지한다
       k=0 이면 temporal_filter(flags, n) 과 완전히 같다"""
    out  = np.zeros(len(flags), dtype=bool)
    run, left = 0, 0                       # run: 연속 검출 수, left: 남은 유지 프레임
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= n:
            left = k                       # 검출 중 — 유지 카운터를 가득 채움
        if run >= n or left > 0:
            out[i] = True
            if run < n:
                left -= 1                  # 검출은 끊겼는데 유지 중 — 카운터 소모
    return out
