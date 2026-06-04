import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
from data_loader import get_data_loader
from model import (
    ROPModelV4_5,
)

# 先不设置GPU，稍后根据命令行参数设置
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"


class BatchGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        
    def save_gradient(self, grad):
        self.gradients = grad
        
    def forward_hook(self, module, input, output):
        self.activations = output
        
    def setup_hooks(self):
        self.hooks = []
        handle = self.target_layer.register_forward_hook(self.forward_hook)
        handle_grad = self.target_layer.register_full_backward_hook(
            lambda m, grad_in, grad_out: self.save_gradient(grad_out[0])
        )
        self.hooks.extend([handle, handle_grad])
        
    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        
    def __call__(self, images, tabular_features, image_counts=None):
        """
        为批量图像生成热力图
        images: (batch_size, num_images, 3, 224, 224)
        返回: heatmaps list，每个元素是 (num_images, H, W) 的热力图
        """
        self.model.eval()
        batch_size, num_images, c, h, w = images.shape
        
        # 注册 hook
        self.setup_hooks()
        
        # 前向传播完整模型
        with torch.enable_grad():
            images_flat = images.view(-1, c, h, w)
            
            # 清空梯度
            self.model.zero_grad()
            
            # 前向传播获取输出
            output = self.model(images, tabular_features)
            
            # 对输出进行反向传播
            target_score = output.sum()
            target_score.backward()
        
        # 获取梯度和激活
        gradients = self.gradients  # (batch_size * num_images, C, H', W')
        activations = self.activations  # (batch_size * num_images, C, H', W')
        
        # 计算权重 (对通道维度求平均)
        weights = gradients.mean(dim=(2, 3))  # (batch_size * num_images, C)
        
        # 生成 CAM: weighted combination of activation maps
        cam = F.relu(
            (weights[:, :, None, None] * activations).sum(dim=1)
        )  # (batch_size * num_images, H', W')
        
        # 清理
        self.remove_hooks()
        self.model.zero_grad()
        
        # 上采样到原始图像尺寸
        cam = F.interpolate(
            cam.unsqueeze(1),  # (batch_size * num_images, 1, H', W')
            size=(h, w),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # (batch_size * num_images, H, W)
        
        # 归一化到 [0, 1]
        cam = cam.view(batch_size, num_images, h, w)
        cam = cam.view(batch_size * num_images, h, w)
        cam = cam.detach().cpu().numpy()
        
        # 归一化
        for i in range(cam.shape[0]):
            cam[i] = cam[i] - cam[i].min()
            if cam[i].max() > 0:
                cam[i] = cam[i] / cam[i].max()
        
        # 重组为 (batch_size, num_images, H, W)
        cam = cam.reshape(batch_size, num_images, h, w)
        
        return cam


def overlay_heatmap_on_image(image, heatmap, alpha=0.4):
    """
    将热力图叠加到原始图像上
    image: (H, W, 3) uint8
    heatmap: (H, W) normalized to [0,1]
    """
    # 确保图像和热力图尺寸匹配
    if heatmap.shape != (image.shape[0], image.shape[1]):
        heatmap = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0]))) / 255.0
    
    # 生成热力图颜色 (JET colormap)
    heatmap_color = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
    
    # 简单的 JET 颜色映射实现
    for i in range(heatmap.shape[0]):
        for j in range(heatmap.shape[1]):
            val = heatmap[i, j]
            if val < 0.25:
                heatmap_color[i, j] = [0, 0, int(255 * val * 4)]  # blue
            elif val < 0.5:
                heatmap_color[i, j] = [0, int(255 * (val - 0.25) * 4), 255]  # cyan
            elif val < 0.75:
                heatmap_color[i, j] = [int(255 * (val - 0.5) * 4), 255, 255 - int(255 * (val - 0.5) * 4)]  # yellow
            else:
                heatmap_color[i, j] = [255, 255 - int(255 * (val - 0.75) * 4), 0]  # red
    
    # 叠加
    overlay = (image.astype(np.float32) * (1 - alpha) + heatmap_color.astype(np.float32) * alpha).astype(np.uint8)
    return overlay


def visualize_attention_weights(
    model,
    images,
    tabular_features,
    sample_idx=0,
    output_dir="output/attention",
):
    """
    可视化交叉注意力的权重
    model: ROPModelV4_5 模型
    images: (batch_size, num_images, 3, 224, 224)
    tabular_features: (batch_size, tabular_feature_dim)
    sample_idx: 要可视化的样本索引
    output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    batch_size, num_images, c, h, w = images.shape
    
    # 获取模型（处理 DataParallel 包装）
    if isinstance(model, nn.DataParallel):
        model_module = model.module
    else:
        model_module = model
    
    with torch.no_grad():
        # 提取图像特征
        images_flat = images.view(-1, c, h, w)
        image_features = model_module.image_encoder(images_flat)
        image_features = image_features.view(batch_size, num_images, -1)
        
        # 处理表格特征
        tab_features = model_module.tabular_mlp(tabular_features).unsqueeze(1)
        
        # 获取当前样本的特征
        current_image_features = image_features[sample_idx]  # (num_images, image_feature_dim)
        current_tab_features = tab_features[sample_idx]       # (1, image_feature_dim)
        
        # 将表格特征与图像特征拼接
        combined_features = torch.cat([current_image_features, current_tab_features], dim=0)
        # 形状: (num_images + 1, image_feature_dim)
        
        # 生成查询向量
        queries = model_module.query_embedding(
            torch.arange(model_module.num_queries, device=combined_features.device)
        )
        # 形状: (num_queries, image_feature_dim)
        
        # 使用交叉注意力机制
        # 注意：MultiheadAttention 期望输入形状为 (seq_len, batch_size, embed_dim)
        attn_input = combined_features.unsqueeze(1)   # (num_images+1, 1, image_feature_dim)
        query_input = queries.unsqueeze(1)            # (num_queries, 1, image_feature_dim)
        
        # 交叉注意力，需要设置 need_weights=True 来获取注意力权重
        attn_output, attn_weights = model_module.attention(
            query_input, attn_input, attn_input, need_weights=True
        )
        # attn_weights shape: (batch_size, num_queries, num_images+1) = (1, 10, 112)
        
        # 提取注意力权重
        attn_weights = attn_weights.squeeze(0)  # (num_queries, num_images+1) = (10, 112)
        
        # 计算每个图像的平均注意力权重（对所有 query 平均）
        # 注意：最后一个位置是表格特征，我们只关注图像部分
        image_attn_weights = attn_weights[:, :num_images].mean(dim=0)  # (num_images,) = (111,)
        
        # 转换为 numpy
        image_attn_weights = image_attn_weights.cpu().numpy()
        
        # 计算表格特征的注意力权重（最后一个位置）
        table_attn_weights = attn_weights[:, num_images:].mean(dim=0).cpu().numpy()
        
        print(f"注意力权重形状: {image_attn_weights.shape}")
        print(f"图像注意力权重范围: [{image_attn_weights.min():.4f}, {image_attn_weights.max():.4f}]")
        print(f"表格注意力权重: {table_attn_weights.mean():.6f}")
        
        # 生成可视化图像
        # 1. 条形图
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(num_images)
        ax.bar(x, image_attn_weights, color='steelblue', alpha=0.8)
        ax.set_xlabel('Image Index', fontsize=12)
        ax.set_ylabel('Attention Weight', fontsize=12)
        ax.set_title(f'Attention Weights for Sample {sample_idx} (num_images={num_images})', fontsize=14)
        ax.set_xlim(-0.5, num_images - 0.5)
        ax.grid(True, alpha=0.3)
        
        # 标注 top-5 最重要的图像
        top5_indices = np.argsort(image_attn_weights)[-5:]
        for idx in top5_indices:
            ax.annotate(f'{idx}', xy=(idx, image_attn_weights[idx]), 
                       xytext=(0, 5), textcoords='offset points',
                       ha='center', fontsize=10, color='red', weight='bold')
        
        plt.tight_layout()
        bar_chart_path = os.path.join(output_dir, f"sample{sample_idx}_attention_bar.png")
        plt.savefig(bar_chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"保存注意力权重条形图: {bar_chart_path}")
        
        # 2. 热力图（2D 矩阵形式）
        fig, ax = plt.subplots(figsize=(10, 8))
        # 显示所有 query 对所有位置的注意力权重
        full_attn_weights = attn_weights.cpu().numpy()  # (num_queries, num_images+1)
        
        im = ax.imshow(full_attn_weights, cmap='YlOrRd', aspect='auto')
        ax.set_xlabel('Position (Image + Table)', fontsize=12)
        ax.set_ylabel('Query Index', fontsize=12)
        ax.set_title(f'Attention Matrix for Sample {sample_idx}', fontsize=14)
        
        # 设置刻度
        ax.set_xticks(np.arange(num_images + 1))
        ax.set_xticklabels([f'Img{i}' for i in range(num_images)] + ['Table'], fontsize=8)
        ax.set_yticks(np.arange(model_module.num_queries))
        ax.set_yticklabels([f'Q{i}' for i in range(model_module.num_queries)], fontsize=8)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight', fontsize=12)
        
        plt.tight_layout()
        heatmap_path = os.path.join(output_dir, f"sample{sample_idx}_attention_matrix.png")
        plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"保存注意力权重矩阵图: {heatmap_path}")
        
        # 3. 保存注意力权重数据
        weights_path = os.path.join(output_dir, f"sample{sample_idx}_attention_weights.txt")
        with open(weights_path, 'w') as f:
            f.write(f"Sample {sample_idx} Attention Weights Analysis\n")
            f.write(f"=" * 60 + "\n\n")
            f.write(f"Configuration:\n")
            f.write(f"  Number of images: {num_images}\n")
            f.write(f"  Number of queries: {model_module.num_queries}\n")
            f.write(f"  Feature dimension: {model_module.image_feature_dim}\n\n")
            
            f.write(f"Attention Weight Statistics:\n")
            f.write(f"  Image attention weights:\n")
            f.write(f"    Min: {image_attn_weights.min():.6f}\n")
            f.write(f"    Max: {image_attn_weights.max():.6f}\n")
            f.write(f"    Mean: {image_attn_weights.mean():.6f}\n")
            f.write(f"    Sum: {image_attn_weights.sum():.6f}\n\n")
            
            f.write(f"  Table attention weights:\n")
            f.write(f"    Weight: {table_attn_weights.mean():.6f}\n")
            f.write(f"    Proportion: {table_attn_weights.mean() / (image_attn_weights.sum() + table_attn_weights.mean()) * 100:.2f}%\n\n")
            
            f.write(f"Comparison:\n")
            f.write(f"  Total image attention: {image_attn_weights.sum():.6f}\n")
            f.write(f"  Total table attention: {table_attn_weights.mean():.6f}\n")
            f.write(f"  Image/Table ratio: {image_attn_weights.sum() / table_attn_weights.mean():.2f}\n\n")
            
            # 分析模型主要依赖什么
            image_total = image_attn_weights.sum()
            table_total = table_attn_weights.mean()
            total = image_total + table_total
            
            f.write(f"Analysis:\n")
            f.write(f"  Image contribution: {image_total / total * 100:.2f}%\n")
            f.write(f"  Table contribution: {table_total / total * 100:.2f}%\n\n")
            
            if table_total > image_total:
                f.write(f"  Conclusion: The model primarily relies on TABLE features for prediction.\n")
                f.write(f"            This suggests that tabular features are more discriminative.\n")
            elif image_total / table_total > 5:
                f.write(f"  Conclusion: The model primarily relies on IMAGE features for prediction.\n")
                f.write(f"            This suggests that image features are more discriminative.\n")
            else:
                f.write(f"  Conclusion: The model uses a BALANCED combination of both.\n")
                f.write(f"            This suggests that both modalities contribute equally.\n")
            
            f.write(f"\n" + "=" * 60 + "\n")
            f.write(f"Image Attention Weights (averaged over queries):\n")
            f.write(f"-" * 60 + "\n")
            for i, weight in enumerate(image_attn_weights):
                f.write(f"Image {i:3d}: {weight:.6f}\n")
            
            f.write(f"\n" + "=" * 60 + "\n")
            f.write(f"Top-10 Most Important Images:\n")
            f.write(f"-" * 60 + "\n")
            for rank, idx in enumerate(top5_indices[::-1]):
                f.write(f"Rank {rank+1:2d}: Image {idx:3d} - {image_attn_weights[idx]:.6f}\n")
            
            f.write(f"\n" + "=" * 60 + "\n")
            f.write(f"Attention Matrix (Query x Position):\n")
            f.write(f"-" * 60 + "\n")
            full_attn = attn_weights.cpu().numpy()
            for q in range(full_attn.shape[0]):
                f.write(f"Query {q:2d}: ")
                for pos in range(full_attn.shape[1]):
                    f.write(f"{full_attn[q, pos]:.4f} ")
                f.write(f"\n")
        
        print(f"保存注意力权重数据: {weights_path}")
        
        return image_attn_weights


def generate_attention_visualization(
    model_path,
    test_data_path,
    batch_size=1,
    image_encoder_name="resnet34",
    use_denoise=False,
    config="config.yaml",
    output_dir="output/attention",
):
    """生成注意力权重可视化"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载测试数据
    test_loader = get_data_loader(
        test_data_path,
        config=config,
        batch_size=batch_size,
        shuffle=False,
        use_denoise=use_denoise,
    )
    print(f"测试数据加载完成，共 {len(test_loader)} 个批次")

    # 初始化模型
    print(f"使用v4.5模型 ROPModelV4_5，图像编码器: {image_encoder_name}")
    model = ROPModelV4_5(
        tabular_feature_dim=34,
        image_encoder_name=image_encoder_name,
        debug=True,
        use_batch_norm=False,
        num_queries=10,
    )

    # 多GPU测试
    if torch.cuda.device_count() > 1:
        print("使用 DataParallel 进行多GPU测试")
        model = nn.DataParallel(model)
    model.to(device)

    # 加载模型权重
    print(f"加载模型权重: {model_path}")
    try:
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(torch.load(model_path, map_location=device))
        else:
            model.load_state_dict(torch.load(model_path, map_location=device))
        print("模型权重加载成功")
    except FileNotFoundError:
        print(f"警告: 找不到模型权重文件 {model_path}，使用随机初始化的模型进行测试")

    model.eval()

    # 只取第一个样本
    print("读取第一个样本...")
    for idx, (images, tabular_features, labels, image_counts) in enumerate(test_loader):
        if images is None:
            continue
        
        print(f"样本 {idx}:")
        print(f"  图像形状: {images.shape}")
        print(f"  表格特征形状: {tabular_features.shape}")
        print(f"  标签: {labels}")
        
        # 移动到设备
        images = images.to(device)
        tabular_features = tabular_features.to(device)
        
        # 生成注意力权重可视化
        print("生成注意力权重可视化...")
        attention_weights = visualize_attention_weights(
            model, images, tabular_features, 
            sample_idx=0, 
            output_dir=output_dir
        )
        
        break  # 只处理第一个样本


def generate_heatmaps(
    model_path,
    test_data_path,
    batch_size=1,
    image_encoder_name="resnet34",
    use_denoise=False,
    config="config.yaml",
    output_dir="output/heatmap",
):
    """生成热力图"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载测试数据
    test_loader = get_data_loader(
        test_data_path,
        config=config,
        batch_size=batch_size,
        shuffle=False,
        use_denoise=use_denoise,
    )
    print(f"测试数据加载完成，共 {len(test_loader)} 个批次")

    # 初始化模型
    print(f"使用v4.5模型 ROPModelV4_5，图像编码器: {image_encoder_name}")
    model = ROPModelV4_5(
        tabular_feature_dim=34,
        image_encoder_name=image_encoder_name,
        debug=True,
        use_batch_norm=False,
        num_queries=10,
    )

    # 多GPU测试
    if torch.cuda.device_count() > 1:
        print("使用 DataParallel 进行多GPU测试")
        model = nn.DataParallel(model)
    model.to(device)

    # 加载模型权重
    print(f"加载模型权重: {model_path}")
    try:
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(torch.load(model_path, map_location=device))
        else:
            model.load_state_dict(torch.load(model_path, map_location=device))
        print("模型权重加载成功")
    except FileNotFoundError:
        print(f"警告: 找不到模型权重文件 {model_path}，使用随机初始化的模型进行测试")

    model.eval()
    
    # 获取目标层 (ResNet34 的 layer4 最后一个卷积层)
    if isinstance(model, nn.DataParallel):
        image_encoder_module = model.module.image_encoder
    else:
        image_encoder_module = model.image_encoder
    
    # 打印模型结构用于调试
    print("图像编码器结构:")
    print(image_encoder_module)
    
    # ResNet34 的 layer4 最后一个 block 的 conv2
    target_layer = None
    if image_encoder_name == "resnet34" or image_encoder_name == "resnet18":
        # ResNet 结构: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]
        try:
            # 尝试找到 layer4 最后一个 block 的 conv2
            if isinstance(image_encoder_module, nn.Sequential):
                # layer4 是索引 7 (0-based)
                if len(image_encoder_module) > 7:
                    layer4 = image_encoder_module[7]
                    if isinstance(layer4, nn.Sequential) and len(layer4) > 0:
                        last_block = layer4[-1]
                        if hasattr(last_block, 'conv2'):
                            target_layer = last_block.conv2
                            print(f"成功找到目标层: layer4[-1].conv2")
            # 如果上面没找到，使用最后一个卷积层
            if target_layer is None:
                print("尝试使用最后一个卷积层作为目标层")
                last_conv = None
                for name, module in image_encoder_module.named_modules():
                    if isinstance(module, nn.Conv2d):
                        last_conv = module
                        print(f"找到卷积层: {name}")
                target_layer = last_conv
        except Exception as e:
            print(f"获取目标层出错: {e}")
            # 尝试使用最后一个卷积层
            print("尝试使用最后一个卷积层作为目标层")
            target_layer = None
            for name, module in image_encoder_module.named_modules():
                if isinstance(module, nn.Conv2d):
                    target_layer = module
    
    print(f"使用目标层: {target_layer}")
    
    # 创建 Grad-CAM
    gradcam = BatchGradCAM(model, target_layer)

    # 只取第一个样本
    print("读取第一个样本...")
    for idx, (images, tabular_features, labels, image_counts) in enumerate(test_loader):
        if images is None:
            continue
        
        print(f"样本 {idx}:")
        print(f"  图像形状: {images.shape}")
        print(f"  表格特征形状: {tabular_features.shape}")
        print(f"  标签: {labels}")
        
        # 移动到设备
        images = images.to(device)
        tabular_features = tabular_features.to(device)
        
        # 生成热力图
        print("生成热力图...")
        heatmaps = gradcam(images, tabular_features, image_counts)
        print(f"热力图形状: {heatmaps.shape}")
        
        # 反标准化图像
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        batch_size, num_images = images.shape[0], images.shape[1]
        
        for sample_idx in range(batch_size):
            for img_idx in range(num_images):
                # 获取原始图像
                img = images[sample_idx, img_idx].cpu().numpy().transpose(1, 2, 0)
                img = img * std + mean
                img = np.clip(img, 0, 1)
                img_uint8 = (img * 255).astype(np.uint8)
                
                # 获取热力图
                heatmap = heatmaps[sample_idx, img_idx]
                
                # 叠加
                overlay = overlay_heatmap_on_image(img_uint8, heatmap)
                
                # 保存
                save_path = os.path.join(output_dir, f"sample{sample_idx}_img{img_idx}.png")
                Image.fromarray(overlay).save(save_path)
                print(f"保存: {save_path}")
                
                # 同时保存原始图像
                orig_path = os.path.join(output_dir, f"sample{sample_idx}_img{img_idx}_original.png")
                Image.fromarray(img_uint8).save(orig_path)
        
        break  # 只处理第一个样本

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="生成ROP检测模型热力图可视化")
    parser.add_argument(
        "--model_path",
        type=str,
        help="模型权重文件路径",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        help="测试数据路径",
    )
    parser.add_argument(
        "--val_data",
        type=str,
        help="验证数据路径",
    )
    parser.add_argument("--batch_size", type=int, help="批量大小")
    parser.add_argument(
        "--model",
        type=str,
        default="v4.5",
        choices=["v1", "v2", "v3", "v3.5", "v4", "v4.5"],
        help="选择模型版本",
    )
    parser.add_argument(
        "--image_encoder",
        type=str,
        default="resnet34",
        choices=[
            "resnet18",
            "resnet34",
            "resnet50",
            "efficientnet_b0",
            "efficientnet_b1",
            "swin_t",
            "swin_s",
            "vit_b_16",
        ],
        help="选择图像编码器",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="选择使用的GPU，例如: 0,1,2",
    )
    parser.add_argument(
        "--use_denoise",
        type=lambda x: x.lower() == "true",
        default=False,
        help="启用图像降噪预处理 (true/false)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config",
        help="配置文件路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/heatmap",
        help="热力图保存目录",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="gradcam",
        choices=["gradcam", "attention"],
        help="选择可视化方法: gradcam (Grad-CAM热力图), attention (注意力权重可视化)",
    )

    args = parser.parse_args()

    # 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"使用GPU: {args.gpu}")

    print(f"使用配置文件: {args.config}")
    # 加载配置文件
    with open(args.config, "r", encoding="utf-8") as f:
        config_yaml = yaml.safe_load(f)

    # 使用命令行参数或配置文件中的值
    model_path = (
        args.model_path if args.model_path else config_yaml["test"]["model_path"]
    )
    test_data = (
        args.test_data
        if args.test_data
        else os.path.join(
            config_yaml["processed_data_path"]["combined"], "test_data.json"
        )
    )
    val_data = (
        args.val_data
        if args.val_data
        else os.path.join(
            config_yaml["processed_data_path"]["combined"], "val_data.json"
        )
    )
    batch_size = (
        args.batch_size if args.batch_size else config_yaml["test"]["batch_size"]
    )

    # 根据选择的方法生成可视化
    if args.method == "gradcam":
        # 使用验证集生成热力图
        print("\n=== 生成 Grad-CAM 热力图 ===")
        generate_heatmaps(
            model_path,
            val_data,
            batch_size,
            image_encoder_name=args.image_encoder,
            use_denoise=args.use_denoise,
            config=args.config,
            output_dir=args.output_dir,
        )
    elif args.method == "attention":
        # 使用验证集生成注意力权重可视化
        print("\n=== 生成注意力权重可视化 ===")
        attention_output_dir = args.output_dir.replace("heatmap", "attention")
        generate_attention_visualization(
            model_path,
            val_data,
            batch_size,
            image_encoder_name=args.image_encoder,
            use_denoise=args.use_denoise,
            config=args.config,
            output_dir=attention_output_dir,
        )
