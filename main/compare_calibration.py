import cv2
import numpy as np
import os
import sys
import glob

BASE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(os.path.dirname(BASE), 'results')
YAML_FILE = os.path.join(RESULT_DIR, 'robot2_front_640x360.yaml')
COLS, ROWS = 9, 7        # 판 칸 수 (한 줄 코너 = COLS - 1개)

# 비교할 사진: 인자로 주거나, 없으면 images 폴더의 가장 최근 사진
src = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(BASE, 'images', '*.png')))[-1]


# 1. 캘리브레이션 결과 읽기
def read(fs, name):
    node = fs.getNode(name).getNode('data')
    return np.array([node.at(i).real() for i in range(node.size())])

fs = cv2.FileStorage(YAML_FILE, cv2.FILE_STORAGE_READ)
K = read(fs, 'camera_matrix').reshape(3, 3)
D = read(fs, 'distortion_coefficients')

# 2. 왜곡 보정
before = cv2.imread(src)
after = cv2.undistort(before, K, D)

# 3. 판의 줄(원래 직선)에 직선을 맞추고, 벗어난 정도를 20배로 그리기
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params = cv2.aruco.CharucoParameters()
params.minMarkers = 1    # 화면 끝 코너도 사용
detector = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard((COLS, ROWS), 0.035, 0.025, dictionary), params)

def draw_lines(img):
    out = (img * 0.45).astype(np.uint8)
    corners, ids, _, _ = detector.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < 8:
        return out, 'board not found'
    pts, ids = corners.reshape(-1, 2), ids.ravel()
    errs = []
    for line in (ids // (COLS - 1), ids % (COLS - 1)):        # 가로줄, 세로줄
        for k in np.unique(line):
            p = pts[line == k]
            if len(p) < 4:
                continue
            vx, vy, x0, y0 = cv2.fitLine(p, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            n = np.array([-vy, vx])
            e = (p - (x0, y0)) @ n                             # 직선까지 거리
            errs += list(e)
            cv2.line(out, (int(x0 - 800 * vx), int(y0 - 800 * vy)), (int(x0 + 800 * vx), int(y0 + 800 * vy)), (0, 200, 0), 1, cv2.LINE_AA)
            for q, d in zip(p, e):
                cv2.line(out, (int(q[0]), int(q[1])), (int(q[0] - 20 * d * n[0]), int(q[1] - 20 * d * n[1])), (0, 0, 255), 2, cv2.LINE_AA)
    for q in pts:
        cv2.circle(out, (int(q[0]), int(q[1])), 2, (0, 255, 255), -1)
    errs = np.abs(errs)
    return out, f'line dev RMS {np.sqrt(np.mean(errs ** 2)):.2f} px, max {errs.max():.2f} px'

def label(img, *texts):
    img = img.copy()
    for i, t in enumerate(texts):
        scale, thick, y = (0.6, 2, 6) if i == 0 else (0.5, 1, 30)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.rectangle(img, (0, y - 4), (tw + 10, y + th + 6), (0, 0, 0), -1)
        cv2.putText(img, t, (5, y + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), thick)
    return img

# 4. 저장: before.png, after.png, compare.png (위: 원본 | 보정, 아래: 직선에서 벗어난 정도)
lines_b, stat_b = draw_lines(before)
lines_a, stat_a = draw_lines(after)
print(f'BEFORE {stat_b}\nAFTER  {stat_a}')
rows = [(label(before, 'BEFORE: raw (factory = no distortion)'), label(after, 'AFTER: undistorted with new calibration')),
        (label(lines_b, 'BEFORE: red = bend from straight line x20', stat_b), label(lines_a, 'AFTER: red = bend from straight line x20', stat_a))]
pad = lambda im: cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))   # 흰 줄 4 px
cv2.imwrite(os.path.join(RESULT_DIR, 'before.png'), before)
cv2.imwrite(os.path.join(RESULT_DIR, 'after.png'), after)
cv2.imwrite(os.path.join(RESULT_DIR, 'compare.png'), pad(np.vstack([np.hstack([pad(a), pad(b)]) for a, b in rows])))
print(f'원본: {src}\n저장: {RESULT_DIR}')
