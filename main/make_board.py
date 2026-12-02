import cv2
import os
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'checkerboards')   # PNG·PDF 저장 폴더
os.makedirs(OUT_DIR, exist_ok=True)

COLS, ROWS = 9, 7            # 칸 수 (가로, 세로). 세로가 홀수면 OpenCV 버전과 상관없이 같은 판
SQUARE_MM, MARKER_MM = 35, 25
PX_PER_MM = 10                # 인쇄 해상도 (10 px/mm ≈ 254 dpi)
A3_MM = (420, 297)

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_MM / 1000, MARKER_MM / 1000, dictionary)

# 판 그리기
w, h = COLS * SQUARE_MM * PX_PER_MM, ROWS * SQUARE_MM * PX_PER_MM
img = board.generateImage((w, h))

# A3 크기로 흰 여백 추가
pad_x = (A3_MM[0] * PX_PER_MM - w) // 2
pad_y = (A3_MM[1] * PX_PER_MM - h) // 2
img = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)

path = os.path.join(OUT_DIR, 'charuco_A3_9x7_35mm.png')
cv2.imwrite(path, img)
print(f'저장: {path} ({img.shape[1]}x{img.shape[0]} px)')

Image.fromarray(img).save(os.path.join(OUT_DIR, 'charuco_A3_9x7_35mm.pdf'), resolution=PX_PER_MM * 25.4)