import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# 1ce9a43ce7b28b460835580591 9b4e33c59b3bc0d50828181592 a2359cfd7b662bf20934550563
 
if __name__ == '__main__':
    model = YOLO('runs/train/yolov8n/weights/best.pt') # select your model.pt path
    model.predict(source='dataset/bupi/val/images',
                  imgsz=640,
                  project='runs/detect',
                  name='exp',
                  save=True,
                  # conf=0.2,
                  # iou=0.7,
                  # agnostic_nms=True,
                  # visualize=True, # visualize model features maps
                  # line_width=2, # line width of the bounding boxes
                  # show_conf=False, # do not show prediction confidence
                  # show_labels=False, # do not show prediction labels
                  # save_txt=True, # save results as .txt file
                  # save_crop=True, # save cropped images with results
                )