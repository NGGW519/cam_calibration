import cv2
import numpy as np
import os
import glob

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE, 'images')
RESULT_DIR = os.path.join(os.path.dirname(BASE), 'results')   # 결과 YAML 저장 폴더 (root/results)
OUT_FILE = os.path.join(RESULT_DIR, 'robot2_front_640x360.yaml')
CALIB_DIR = os.path.join(IMG_DIR, 'calib')      # 코너·커버리지 그림 저장 폴더

# 판 설정 (인쇄 후 자로 잰 값으로 고치기)
COLS, ROWS = 9, 7
SQUARE_SIZE = 0.035
MARKER_SIZE = 0.025
MIN_CORNERS = 8          # 코너가 이보다 적게 보인 사진은 안 씀
FLAGS = 0                # 0 = 왜곡 5계수 / cv2.CALIB_FIX_K3 = k3 빼고 계산
FACTORY = (454.83, 454.57, 327.68, 185.13)   # SENTINEX 전면(RealSense cam) 공장값 fx, fy, cx, cy

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_SIZE, MARKER_SIZE, dictionary)
detector = cv2.aruco.CharucoDetector(board)

objpoints, imgpoints, used = [], [], []
images = sorted(glob.glob(os.path.join(IMG_DIR, '*.png')))
os.makedirs(CALIB_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 1. 사진마다 코너 찾기
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is not None and len(ids) >= MIN_CORNERS:
        obj, imgp = board.matchImagePoints(corners, ids)
        objpoints.append(obj)
        imgpoints.append(imgp)
        used.append(fname)
        cv2.aruco.drawDetectedCornersCharuco(img, corners.reshape(-1, 1, 2), ids)
    cv2.imwrite(os.path.join(CALIB_DIR, 'corners_' + os.path.basename(fname)), img)
    cv2.imshow('corners', img)
    cv2.waitKey(200)

print(f'사용: {len(used)}/{len(images)}장')
if len(used) < 10:
    raise SystemExit('쓸 수 있는 사진이 10장 미만입니다. 더 찍어 주세요.')

# 2. 화면 커버리지 확인 (모서리까지 점이 차야 함)
h, w = gray.shape
cover = np.zeros((h, w, 3), np.uint8)
for ip in imgpoints:
    for x, y in ip.reshape(-1, 2):
        cv2.circle(cover, (int(x), int(y)), 2, (0, 255, 0), -1)
cv2.imwrite(os.path.join(CALIB_DIR, 'coverage.png'), cover)
cv2.imshow('coverage', cover)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 3. 캘리브레이션
rms, mtx, dist, _, _, std, _, per_view = cv2.calibrateCameraExtended(
    objpoints, imgpoints, (w, h), None, None, flags=FLAGS)

# 4. 결과 출력
print(f'\nRMS 재투영 오차: {rms:.3f} px')
for fname, e in zip(used, per_view.ravel()):
    print(f'  {os.path.basename(fname)}: {e:.3f} px')

names = ['fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3']
values = [mtx[0, 0], mtx[1, 1], mtx[0, 2], mtx[1, 2], *dist.ravel()[:5]]
print('\n          값      ±오차    공장값')
for i, (name, v) in enumerate(zip(names, values)):
    factory = f'{FACTORY[i]:8.2f}' if i < 4 else ''
    print(f'{name}: {v:10.4f}  ±{std[i, 0]:.4f}  {factory}')

# 5. ROS camera_info 형식으로 저장
def fmt(a):
    return ', '.join(f'{v:.6f}' for v in np.ravel(a))

P = np.hstack([mtx, np.zeros((3, 1))])
with open(OUT_FILE, 'w') as f:
    f.write(f"""image_width: {w}
image_height: {h}
camera_name: front_color
camera_matrix:
  rows: 3
  cols: 3
  data: [{fmt(mtx)}]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [{fmt(dist)}]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [{fmt(P)}]
""")
print(f'\n저장: {OUT_FILE}')

# 6. 왜곡 보정 확인 (원본 | 보정)
img = cv2.imread(used[0])
cv2.imshow('original | undistorted', np.hstack([img, cv2.undistort(img, mtx, dist)]))
cv2.waitKey(0)
cv2.destroyAllWindows()