from ultralytics import YOLO

def main():
    # 1. Load model
    model = YOLO('yolov8n.pt')

    # 2. Chạy huấn luyện
    # Lưu ý: Sửa workers=2 hoặc 4 để tránh quá tải CPU trên Windows
    model.train(
        data='C:/Users/xuanh/Downloads/project_AI_demo giao thông/datasets/data.yaml',
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,      # Sử dụng GPU NVIDIA
        workers=2      # Giảm số lượng luồng xử lý ảnh để tránh lỗi multiprocessing
    )

if __name__ == '__main__':
    main()