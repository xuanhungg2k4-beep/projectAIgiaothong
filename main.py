import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR

# 1. Khởi tạo các Model
vehicle_model = YOLO('yolov8n.pt')         # Model nhận diện xe (tự tải về)
plate_model = YOLO('runs/detect/train/weights/best.pt') # Model bạn vừa train xong
ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False) # Model đọc chữ

# 2. Đọc Video hoặc Ảnh
input_path = "video_test.mp4" # Thay bằng file video của bạn
cap = cv2.VideoCapture(input_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Bước A: Phát hiện Phương tiện
    results = vehicle_model(frame, verbose=False)
    for res in results:
        boxes = res.boxes
        for box in boxes:
            cls = int(box.cls[0])
            # Chỉ lọc lấy: car (2), motorcycle (3), bus (5), truck (7)
            if cls in [2, 3, 5, 7]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vehicle_img = frame[y1:y2, x1:x2]

                # Bước B: Phát hiện Biển số (trong vùng ảnh xe)
                plate_results = plate_model(vehicle_img, verbose=False)
                for p_res in plate_results:
                    for p_box in p_res.boxes:
                        px1, py1, px2, py2 = map(int, p_box.xyxy[0])
                        plate_img = vehicle_img[py1:py2, px1:px2]

                        # Bước C: Đọc chữ bằng OCR
                        # Tiền xử lý ảnh biển số (chuyển xám để OCR chuẩn hơn)
                        plate_img_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
                        ocr_res = ocr.ocr(plate_img_gray, cls=True)

                        if ocr_res[0]:
                            plate_text = "".join([line[1][0] for line in ocr_res[0]])
                            plate_text = plate_text.replace(" ", "").upper() # Làm sạch chuỗi
                            
                            # Vẽ khung và hiện chữ lên màn hình
                            cv2.rectangle(frame, (x1+px1, y1+py1), (x1+px2, y1+py2), (0, 255, 0), 2)
                            cv2.putText(frame, plate_text, (x1+px1, y1+py1-10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("DEMO GIAO THONG", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()