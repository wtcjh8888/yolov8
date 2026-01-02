import json
from collections import defaultdict, Counter

# 读取JSON文件
file_path = 'dataset/bupi/Annotations1/anno_train.json'  # 替换为你的JSON文件路径

try:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 收集数据
    defect_names = []  # 所有标注（用于计数）
    class_images = defaultdict(set)  # 每个类别的图片集合（自动去重）
    all_images = set()  # 所有图片集合（用于计算总图片数）
    
    for item in data:
        defect_name = item.get('defect_name')
        image_name = item.get('name')
        if defect_name and image_name:
            defect_names.append(defect_name)
            class_images[defect_name].add(image_name)
            all_images.add(image_name)  # 收集所有图片
    
    # 统计标注数量
    class_counts = Counter(defect_names)
    unique_classes = set(defect_names)
    
    # 1. 基本信息
    print(f"总类别数量: {len(unique_classes)}")
    print(f"总标注数量: {len(defect_names)}")
    print(f"总图片数量: {len(all_images)} 张")
    
    # 2. 按字母顺序排列
    print("\n【按类别名称排序】")
    for idx, cls in enumerate(sorted(unique_classes), 1):
        print(f"{idx}. {cls}: {class_counts[cls]} 个标注")
    
    # 3. 按数量从多到少排名
    print("\n【按数量从多到少排序】")
    sorted_classes = class_counts.most_common()
    for rank, (cls, count) in enumerate(sorted_classes, 1):
        print(f"第{rank}名: {cls} → {count} 个标注")
    
    # 4. 前九类详细统计
    top9 = class_counts.most_common(9)
    top9_total_annotations = sum(count for _, count in top9)
    
    # 收集前9类涉及的所有图片（去重）
    top9_images = set()
    for cls, _ in top9:
        top9_images.update(class_images[cls])  # 合并所有图片集合
    
    print(f"\n【前九类覆盖统计】")
    print(f"类别数量: {len(top9)} 类  （共 {len(unique_classes)} 类）")
    print(f"标注总数: {top9_total_annotations} 个 （占总标注 {top9_total_annotations / len(defect_names) * 100:.2f}%）")
    print(f"图片张数: {len(top9_images)} 张 （占总图片 {len(top9_images) / len(all_images) * 100:.2f}%）")
    
    print("\n" + "="*70)
    print(f"{'排名':<4} {'类别':<12} {'标注数':<8} {'图片张数':<10} {'单图平均':<10}")
    print("="*70)
    
    for rank, (cls, count) in enumerate(top9, 1):
        image_count = len(class_images[cls])
        avg_per_image = count / image_count if image_count > 0 else 0
        print(f"{rank:<4} {cls:<12} {count:<8} {image_count:<10} {avg_per_image:<10.2f}")
    
    # 如果总类别少于9类，给出提示
    if len(unique_classes) < 9:
        print(f"\n注：实际类别仅 {len(unique_classes)} 类（少于9类）")

except FileNotFoundError:
    print(f"错误: 文件 '{file_path}' 不存在")
except json.JSONDecodeError:
    print(f"错误: 文件 '{file_path}' 不是有效的JSON格式")
except Exception as e:
    print(f"发生未知错误: {e}")