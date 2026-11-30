"""
================================================================================
SOMA SAR-光学图像配准数据集加载器
================================================================================
作用：
  1. 扫描指定数据集目录（支持 OSdataset、WHU-SEN-City、SEN1-2、GFGE 等），配对读取 SAR 与光学图像；
  2. 训练/测试阶段动态对 SAR 图像施加随机仿射几何变换（旋转、平移、缩放），
     并利用逆变换矩阵精确计算逐像素真值位移场（warp / flow）供端到端监督。
================================================================================
"""
import os
import torch
import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import cv2


class SODataset(Dataset):
    """SAR-Optical 跨模态图像配准数据集。"""

    def __init__(self, root, split='train', transform=None, apply_transform=True, dataset_folder=None):
        self.transform = transform
        self.apply_transform = apply_transform  # 是否对 SAR 图像施加随机仿射扰动并生成真值位移场
        self.pairs = []

        if dataset_folder is None:
            dataset_folders = ['OSdataset', 'WHU-SEN-City', 'SEN1-2']
        else:
            dataset_folders = dataset_folder

        # 遍历各个子数据集的 sar/ 与 opt/ 目录，按文件名配对
        for ds in dataset_folders:
            sar_dir = os.path.join(root, ds, split, 'sar')
            opt_dir = os.path.join(root, ds, split, 'opt')

            if not os.path.isdir(sar_dir) or not os.path.isdir(opt_dir):
                continue

            # GFGE 数据集的文件名带前缀（sarXXXX.png / optXXXX.png），需按编号单独配对
            if ds == 'GFGE':
                sar_files = sorted([f for f in os.listdir(sar_dir) if f.startswith('sar')])
                opt_files = sorted([f for f in os.listdir(opt_dir) if f.startswith('opt')])

                for opt_file in opt_files:
                    idx = opt_file.replace('opt', '').replace('.png', '')
                    sar_file = f'sar{idx}.png'
                    sar_path = os.path.join(sar_dir, sar_file)
                    opt_path = os.path.join(opt_dir, opt_file)

                    if os.path.isfile(sar_path) and os.path.isfile(opt_path):
                        self.pairs.append((sar_path, opt_path))

            # 其余数据集（SEN1-2 / WHU-SEN-City / OSdataset）sar 与 opt 同名配对
            for filename in sorted(os.listdir(sar_dir)):
                sar_path = os.path.join(sar_dir, filename)
                opt_path = os.path.join(opt_dir, filename)
                if os.path.isfile(sar_path) and os.path.isfile(opt_path):
                    self.pairs.append((sar_path, opt_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        """按索引 index 读取第 index 对 SAR-光学图像，执行可选仿射扰动与张量预处理后返回字典。"""
        # 1. 从预先扫描好的路径列表中取出第 index 对图像的文件路径
        sar_path, opt_path = self.pairs[index]
        # 2. 用 PIL 打开图像并统一转为 3 通道 RGB 格式（确保单通道 SAR 图也能送入 ResNet50 与 DINOv2）
        sar_original = Image.open(sar_path).convert('RGB')
        opt_original = Image.open(opt_path).convert('RGB')

        # 3. 初始化真值位移场和扰动后的 SAR 图像（默认不扰动，直接等于原图）
        warp_map = None
        sar_transformed = sar_original
        if self.apply_transform:
            # 4. 对已对齐的 SAR 原图施加随机仿射变换，生成“未对齐输入图”、逐像素真值位移场 warp_map 与 2x3 矩阵 M
            sar_transformed, warp_map, M = self.apply_geometric_transform(sar_original)

        if self.transform:
            # 5. 若传入了预处理函数（如 ToTensor()），将 3 张 PIL 图像依次转为归一化后的 PyTorch Tensor [3, H, W]
            sar_original = self.transform(sar_original)
            opt_original = self.transform(opt_original)
            sar_transformed = self.transform(sar_transformed)

        # 6. 将成对图像打包成字典返回，方便训练/测试时按字段名取用
        out = {
            'sar_original': sar_original,       # 未经扰动的原始 SAR 图（仅用于可视化对照）
            'opt_original': opt_original,       # 原始光学参考图（作为对齐目标）
            'sar_transformed': sar_transformed, # 经过随机仿射扰动后的 SAR 图（作为待配准输入）
        }
        # 7. 若生成了真值位移场，一并存入字典供损失函数监督与误差评估
        if self.apply_transform and warp_map is not None:
            out['warp'] = warp_map
            out['M'] = M
        return out

    def apply_geometric_transform(self, img):
        """对输入图像施加随机仿射变换（旋转 + 平移 + 缩放），并返回变换后图像、位移场与仿射矩阵。"""
        img_np = np.array(img)
        h, w, _ = img_np.shape

        # 随机采样仿射参数（旋转角 ±20°、平移 ±50px、缩放可按实验需求调整）
        angle = np.random.uniform(-20, 20)
        tx = np.random.uniform(-50, 50)
        ty = np.random.uniform(-50, 50)
        scale = np.random.uniform(1.0, 1.0)

        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[:, 2] += [tx, ty]

        # 计算该仿射变换对应的逐像素逆向位移场（真值 flow）
        flow = self.compute_flow_map(h, w, M)
        transformed_img = cv2.warpAffine(img_np, M, (w, h), flags=cv2.INTER_LINEAR)

        return Image.fromarray(transformed_img), flow, M

    def compute_flow_map(self, h, w, M):
        """根据 2x3 仿射矩阵 M 的逆矩阵，计算变换后图像每个像素对齐回原图的二维位移 (dx, dy)。"""
        # 1. 对正向仿射矩阵 M 求逆，得到“从变换后图像回到原图”的 2x3 逆仿射矩阵 M_inv
        M_inv = cv2.invertAffineTransform(M)
        # 2. 生成全图所有像素的原始网格坐标 (x, y)，形状为 (H, W, 2)
        coords = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1)
        # 3. 在最后一维末尾拼接全 1，变成齐次坐标 (x, y, 1)，形状 (H, W, 3)，才能与 2x3 矩阵相乘
        coords_homo = np.concatenate([coords, np.ones((*coords.shape[:2], 1))], axis=-1)
        # 4. 用爱因斯坦求和批量做矩阵乘法：对每个像素点计算 M_inv @ [x, y, 1]^T，得到对应原图的新坐标 (x', y')
        new_coords = np.einsum('ij,hwj->hwi', M_inv, coords_homo)
        # 5. 新坐标减去当前坐标，即得到每个像素对齐回原图所需的相对位移向量 (dx, dy) = (x'-x, y'-y)
        flow = new_coords - coords.astype(np.float32)

        # 6. 转为 float32 类型的 PyTorch 张量返回，形状为 [H, W, 2]
        return torch.tensor(flow, dtype=torch.float32)
