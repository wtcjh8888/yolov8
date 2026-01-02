import os
import shutil
from pathlib import Path

# ------------------- 配置参数 -------------------
labels_dir = 'dataset/bupi/labels_yolo'  # YOLO标签文件夹路径
images_dir = 'dataset/bupi/defect_Images1'        # 图片文件夹路径
output_labels_dir = 'dataset/bupi/labels_top9'  # 输出标签文件夹
output_images_dir = 'dataset/bupi/images_top9'  # 输出图片文件夹
target_classes = list(range(0, 9))  # 保留类别索引 0-8
# -----------------------------------------------

def filter_and_copy_yolo_data(labels_dir, images_dir, output_labels_dir, 
                              output_images_dir, target_classes):
    """
    筛选YOLO格式数据：只保留指定类别，复制对应的图片和标签
    
    参数:
        labels_dir: 原始标签文件夹
        images_dir: 原始图片文件夹
        output_labels_dir: 输出标签文件夹
        output_images_dir: 输出图片文件夹
        target_classes: 要保留的类别索引列表，如[0,1,2,3,4,5,6,7,8]
    """
    
    # 创建输出目录
    os.makedirs(output_labels_dir, exist_ok=True)
    os.makedirs(output_images_dir, exist_ok=True)
    
    # 支持的图片格式
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # 统计信息
    total_files = 0
    kept_files = 0
    skipped_no_target = 0
    skipped_no_image = 0
    class_stats = {cls: 0 for cls in target_classes}
    
    print(f"开始处理标签文件夹: {labels_dir}")
    print(f"保留类别: {target_classes}")
    print("-" * 60)
    
    # 遍历所有标签文件
    for label_file in Path(labels_dir).glob('*.txt'):
        total_files += 1
        
        # 读取标签内容
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 筛选符合条件的标注行
        filtered_lines = []
        for line in lines:
            line = line.strip()
            if not line:  # 跳过空行
                continue
            
            parts = line.split()
            if len(parts) < 5:  # YOLO格式需要至少5个值
                continue
            
            # 第一个值是类别索引
            try:
                class_id = int(float(parts[0]))
                if class_id in target_classes:
                    filtered_lines.append(line)
                    class_stats[class_id] += 1
            except ValueError:
                continue  # 跳过格式错误的行
        
        # 如果没有符合条件的标注，跳过
        if not filtered_lines:
            skipped_no_target += 1
            continue
        
        # 保存筛选后的标签文件
        output_label_path = os.path.join(output_labels_dir, label_file.name)
        with open(output_label_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(filtered_lines))
        
        # 查找并复制对应的图片文件
        base_name = label_file.stem
        image_found = False
        
        for ext in img_extensions:
            image_path = os.path.join(images_dir, base_name + ext)
            if os.path.exists(image_path):
                output_image_path = os.path.join(output_images_dir, base_name + ext)
                shutil.copy2(image_path, output_image_path)  # 保留元数据
                image_found = True
                break
        
        if image_found:
            kept_files += 1
            if kept_files % 100 == 0:
                print(f"已处理: {kept_files} 个有效样本...")
        else:
            skipped_no_image += 1
            # 删除没有对应图片的标签文件
            os.remove(output_label_path)
    
    # 输出统计信息
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"总计标签文件: {total_files} 个")
    print(f"保留的有效文件: {kept_files} 个")
    print(f"跳过（无目标类别）: {skipped_no_target} 个")
    print(f"跳过（无对应图片）: {skipped_no_image} 个")
    print(f"\n类别统计（前9类）:")
    
    # 按类别索引排序显示
    for cls in sorted(class_stats.keys()):
        print(f"  类别 {cls}: {class_stats[cls]} 个标注")
    
    print(f"\n输出路径:")
    print(f"  标签: {output_labels_dir}")
    print(f"  图片: {output_images_dir}")

# 执行筛选
filter_and_copy_yolo_data(labels_dir, images_dir, output_labels_dir, 
                          output_images_dir, target_classes)