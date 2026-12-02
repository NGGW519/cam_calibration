# SENTINEX의 ~/vision_test/cam_calib/ 에 두고 그 폴더에서 실행 (사진은 ./images/ 에 저장)

import cv2
import datetime
import os
import rclpy
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

TOPIC = '/camera/front/color/image_raw'   # 후면은 /camera/back/color/image_raw
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 카메라(ROS 토픽) 준비
rclpy.init()
node = rclpy.create_node('charuco_capture')
bridge = CvBridge()
os.makedirs('./images', exist_ok=True)

# 캡처 루프
while True:
    # Enter를 누르면 저장, q를 입력하면 종료
    key = input("Enter=저장, q=종료: ")
    if key == 'q':
        break

    # 프레임 한 장 받기
    ok, msg = wait_for_message(Image, node, TOPIC, time_to_wait=3.0)
    if not ok:
        print("카메라에서 프레임을 가져올 수 없습니다.")
        continue
    frame = bridge.imgmsg_to_cv2(msg, 'bgr8')

    # 화면이 없으니 마커 개수로 판이 잘 보이는지 확인
    _, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dictionary)
    n = 0 if ids is None else len(ids)

    # 파일 이름에 현재 날짜와 시간을 추가하여 저장
    filename = datetime.datetime.now().strftime("./images/capture_%Y%m%d_%H%M%S_%f.png")
    cv2.imwrite(filename, frame)
    print(f"{filename} 저장 (마커 {n}개)")

# 자원 해제
node.destroy_node()
rclpy.shutdown()