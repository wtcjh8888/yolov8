import cv2
import os

# ================= 配置区域 =================

# 类别名（按索引对应）
CLASS_NAMES = [
    "Knot ",    # 0 pedestrian
    "Foreign Fiber",   # 1
    "Coarse Yarn",  # 2
    "Spandex Break",      # 3
    "Warp Knot",      # 4
    "Weft Shrinkage",    # 5
    "Loose Warp", # 6
    "Sizing Stain",  # 7 awning-tricycle
    "Hole",      # 8
]

# 你给的 10 个颜色（RGB → 转成 OpenCV 的 BGR）
COLORS = {
    0: (255, 42, 4),    # (4, 42, 255)
    1: (235, 219, 11),  # (11, 219, 235)
    2: (243, 243, 243), # (243, 243, 243)
    3: (183, 223, 0),   # (0, 223, 183)
    4: (104, 31, 17),   # (17, 31, 104)
    5: (221, 111, 255), # (255, 111, 221)
    6: (79, 68, 255),   # (255, 68, 79)
    7: (0, 237, 204),   # (204, 237, 0)
    8: (68, 243, 0),    # (0, 243, 68)
}

# YOLO 标签所在目录（txt）
LABELS_DIR = r'D:\ultralytics-bupi-main\dataset\bupi\train\labels'

# 对应图片所在目录
IMAGES_DIR = r'D:\ultralytics-bupi-main\dataset\bupi\train\images'

# 输出结果目录（建议英文路径）
OUTPUT_DIR = r'D:\ultralytics-bupi-main\dataset\daikuangyolo\train'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 字体相关（尽量贴近 r.plot(font_size=6) 的效果）
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1      # 小一点
FONT_THICKNESS = 1      # 线宽 1
TEXT_COLOR = (0, 0, 0)  # 黑字


# ================= 工具函数 =================

def load_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: cannot load image: {image_path}")
    return img


def draw_boxes_from_label(image, label_path):
    h_img, w_img = image.shape[:2]

    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            cls_id = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:5])

            # YOLO 归一化坐标 -> 像素
            x_c *= w_img
            y_c *= h_img
            w *= w_img
            h *= h_img

            x1 = int(x_c - w / 2)
            y1 = int(y_c - h / 2)
            x2 = int(x_c + w / 2)
            y2 = int(y_c + h / 2)

            # 边界裁剪
            x1 = max(0, min(w_img - 1, x1))
            y1 = max(0, min(h_img - 1, y1))
            x2 = max(0, min(w_img - 1, x2))
            y2 = max(0, min(h_img - 1, y2))

            # 颜色 & 类名
            color = COLORS.get(cls_id, (0, 255, 0))
            name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"class_{cls_id}"

            # 画框（线宽 2，和你 r.plot 里 line_width=2 对齐）
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # 文字位置：基于框左上角，往上挪一点，类似 r.plot
            label = name
            (tw, th), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)

            # 先算一个理想位置：在框上方一点
            text_x = x1
            text_y = y1 - 4

            # 如果太靠上（出界），就改到框内
            if text_y - th - 2 < 0:
                text_y = y1 + th + 2

            # 画背景框，让文字更清晰（用和框一样的颜色）
            cv2.rectangle(
                image,
                (text_x, text_y - th - 2),
                (text_x + tw + 2, text_y + baseline),
                color,
                thickness=-1
            )

            # 画文字（黑色小字体，位置跟上面的背景对应）
            cv2.putText(
                image,
                label,
                (text_x + 1, text_y - 2),
                FONT,
                FONT_SCALE,
                TEXT_COLOR,
                FONT_THICKNESS,
                cv2.LINE_AA
            )

    return image


# ================= 主逻辑 =================

def main():
    label_files = [os.path.join(LABELS_DIR, f)
                   for f in os.listdir(LABELS_DIR) if f.endswith('.txt')]
    print(f"Found {len(label_files)} label files.")

    for i, label_path in enumerate(label_files):
        base = os.path.splitext(os.path.basename(label_path))[0]

        # 尝试多种图像后缀
        img_path = None
        for ext in ['.jpg', '.png', '.jpeg', '.bmp']:
            p = os.path.join(IMAGES_DIR, base + ext)
            if os.path.exists(p):
                img_path = p
                break

        if img_path is None:
            print(f"[{i+1}] Warning: no image found for {base}")
            continue

        img = load_image(img_path)
        if img is None:
            continue

        img_vis = draw_boxes_from_label(img, label_path)

        save_path = os.path.join(OUTPUT_DIR, f"{base}.jpg")
        ok = cv2.imwrite(save_path, img_vis)
        if ok:
            print(f"[{i+1}] Saved: {save_path}")
        else:
            print(f"[{i+1}] Error: failed to save {save_path}")


if __name__ == "__main__":
    main()
