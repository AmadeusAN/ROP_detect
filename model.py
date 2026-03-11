import torch
import torch.nn as nn
import torchvision.models as models


class ROPModel(nn.Module):
    def __init__(self, tabular_feature_dim):
        """初始化模型"""
        super(ROPModel, self).__init__()

        # 图像编码器 - 使用轻量级的MobileNetV3 Small
        self.image_encoder = models.mobilenet_v3_small(pretrained=True)
        # 移除最后的全连接层
        self.image_encoder = nn.Sequential(*list(self.image_encoder.children())[:-1])
        # 图像特征维度
        self.image_feature_dim = 576

        # 表格特征MLP
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(self.image_feature_dim + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, images, tabular_features):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)
        # 展平特征
        image_features = image_features.view(batch_size, num_images, -1)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, 32)
        tabular_features = tabular_features.unsqueeze(1)
        # 复制表格特征以匹配图像数量 (batch_size, num_images, 32)
        tabular_features = tabular_features.expand(-1, num_images, -1)

        # 拼接特征
        combined_features = torch.cat([image_features, tabular_features], dim=2)

        # 计算每个图像的概率
        probabilities = []
        for i in range(num_images):
            # 取出第i个图像的特征
            feature = combined_features[:, i, :]
            # 计算概率
            prob = self.fusion(feature)
            probabilities.append(prob)

        # 堆叠概率
        probabilities = torch.stack(probabilities, dim=1)

        # 对多个图像的概率取平均
        final_prob = torch.mean(probabilities, dim=1)

        # 确保输出形状与标签形状匹配
        final_prob = final_prob.squeeze()

        return final_prob


if __name__ == "__main__":
    # 测试模型
    model = ROPModel(tabular_feature_dim=34)  # 表格特征维度为34

    # 生成随机输入
    batch_size = 4
    num_images = 3
    images = torch.randn(batch_size, num_images, 3, 224, 224)
    tabular_features = torch.randn(batch_size, 34)

    # 前向传播
    output = model(images, tabular_features)

    print(f"输入图像形状: {images.shape}")
    print(f"输入表格特征形状: {tabular_features.shape}")
    print(f"输出概率形状: {output.shape}")
    print(f"输出概率: {output}")
