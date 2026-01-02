import os
import shutil
import random
from pathlib import Path

def split_dataset(image_folder: str, label_folder: str, output_folder: str, train_ratio: float = 0.8):
    # 创建输出文件夹及子文件夹
    output_folder = Path(output_folder)
    train_folder = output_folder / "train"
    val_folder = output_folder / "val"
    train_folder.mkdir(parents=True, exist_ok=True)
    val_folder.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图片文件
    image_files = sorted(Path(image_folder).glob('*.*'))
    
    # ✅ 修复：确保图片和标签一一对应（在正确的标签文件夹中查找）
    image_files = [
        f for f in image_files 
        if (Path(label_folder) / f.with_suffix('.txt').name).exists()
    ]
    
    # 新增：检查是否找到有效文件
    if not image_files:
        print(f"❌ 错误：在 {image_folder} 中没有找到任何有对应标签的图片文件！")
        print(f"请确保标签文件存在于 {label_folder} 目录中，且文件名与图片相同（扩展名为.txt）")
        return
    
    # 打乱文件顺序
    dataset = list(zip(image_files, [Path(label_folder) / f.with_suffix('.txt').name for f in image_files]))
    random.shuffle(dataset)
    
    # 计算训练集和验证集数量
    total_images = len(dataset)
    train_size = int(total_images * train_ratio)
    
    # 划分训练集和验证集
    train_data = dataset[:train_size]
    val_data = dataset[train_size:]
    
    # 定义一个函数来移动文件
    def move_files(data, folder_name):
        for image_path, label_path in data:
            # 复制图片
            shutil.copy(image_path, folder_name / 'images' / image_path.name)
            # 复制标签
            shutil.copy(label_path, folder_name / 'labels' / label_path.name)
    
    # 创建子文件夹用于存放图片和标签
    (train_folder / 'images').mkdir(parents=True, exist_ok=True)
    (train_folder / 'labels').mkdir(parents=True, exist_ok=True)
    (val_folder / 'images').mkdir(parents=True, exist_ok=True)
    (val_folder / 'labels').mkdir(parents=True, exist_ok=True)
    
    # 移动文件到对应的训练集和验证集文件夹
    move_files(train_data, train_folder)
    move_files(val_data, val_folder)
    
    print(f"✅ Dataset split complete! {train_size} images in training set, {total_images - train_size} in validation set.")

if __name__ == "__main__":
    # ==================== 在这里直接指定路径 ====================
    image_folder = "dataset/buliao/images_top9"      # 图片文件夹路径
    label_folder = "dataset/buliao/labels_top9"    # 标签文件夹路径
    output_folder = "dataset/split_output1"                  # ⚠️ 输出文件夹不要和输入相同！
    # ==========================================================
    
    # 划分数据集，默认按 8:2 划分
    split_dataset(image_folder, label_folder, output_folder)