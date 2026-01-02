import json
import os
from collections import Counter
from PIL import Image

# ------------------- 配置参数 -------------------
json_path = 'dataset/bupi/Annotations1/anno_train.json'
images_dir = 'dataset/bupi/defect_Images1'  # 图片所在目录
output_dir = 'dataset/bupi/labels_yolo'  # YOLO格式输出目录
target_class_num = 34  # 保留前34个类别（0-33）
# -----------------------------------------------

def get_image_size(image_path):
    """获取图片尺寸"""
    try:
        with Image.open(image_path) as img:
            return img.width, img.height
    except Exception as e:
        print(f"无法读取图片 {image_path}: {e}")
        return None, None

def create_yolo_labels(json_path, images_dir, output_dir, target_class_num=34):
    """创建YOLO格式标注文件"""
    
    # 1. 读取JSON数据
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 2. 统计类别数量并排序
    defect_names = [item.get('defect_name') for item in data if item.get('defect_name')]
    class_counts = Counter(defect_names)
    
    # 获取前N个类别（按数量从多到少）
    top_classes = [cls for cls, _ in class_counts.most_common(target_class_num)]
    
    # 创建类别映射（name -> index）
    class_to_idx = {cls: idx for idx, cls in enumerate(top_classes)}
    
    print(f"保留类别数: {len(class_to_idx)}")
    print(f"总标注数: {len(data)}")
    print(f"前10个类别映射:")
    for i, (cls, idx) in enumerate(list(class_to_idx.items())[:10]):
        print(f"  {idx}: {cls} ({class_counts[cls]}个标注)")
    
    # 3. 按图片名分组标注
    image_annotations = {}
    for item in data:
        defect_name = item.get('defect_name')
        if defect_name not in class_to_idx:
            continue  # 跳过不在前N类的标注
        
        image_name = item.get('name')
        if image_name not in image_annotations:
            image_annotations[image_name] = []
        
        image_annotations[image_name].append({
            'defect_name': defect_name,
            'bbox': item.get('bbox', []),
            'class_idx': class_to_idx[defect_name]
        })
    
    # 4. 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 5. 生成YOLO格式文件
    success_count = 0
    skip_count = 0
    
    for image_name, annotations in image_annotations.items():
        # 获取图片尺寸
        image_path = os.path.join(images_dir, image_name)
        img_w, img_h = get_image_size(image_path)
        
        if img_w is None or img_h == 0:
            skip_count += 1
            continue
        
        # 生成标注文件
        txt_basename = os.path.splitext(image_name)[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_basename)
        
        lines = []
        for ann in annotations:
            bbox = ann['bbox']
            if len(bbox) != 4:
                continue
            
            # 转换为YOLO格式（归一化）
            x_min, y_min, x_max, y_max = bbox
            x_center = ((x_min + x_max) / 2) / img_w
            y_center = ((y_min + y_max) / 2) / img_h
            width = (x_max - x_min) / img_w
            height = (y_max - y_min) / img_h
            
            # 确保值在[0,1]范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            lines.append(f"{ann['class_idx']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        
        # 写入文件
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        success_count += 1
    
    print(f"\n成功生成: {success_count} 个TXT标注文件")
    print(f"跳过图片: {skip_count} 个（无法读取尺寸）")
    print(f"\nYOLO格式文件保存至: {output_dir}")
    
    # 6. 可选：生成类别名称文件
    names_file = os.path.join(output_dir, 'classes.txt')
    with open(names_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(top_classes))
    
    print(f"类别名称文件: {names_file}")

# 执行
create_yolo_labels(json_path, images_dir, output_dir, target_class_num)