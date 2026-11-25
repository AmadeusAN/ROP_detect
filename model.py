import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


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
        # 保持与标签相同的维度
        return final_prob


class ROPModelV2(nn.Module):
    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
    ):
        """初始化模型"""
        super(ROPModelV2, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )

            # 融合层 - 升级版本，使用注意力机制
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )

            # 融合层 - 升级版本，使用注意力机制
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        # 注意力机制用于图像特征
        self.image_attention = nn.Sequential(
            nn.Linear(self.image_feature_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
            nn.Softmax(dim=1),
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

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, 64)
        tabular_features = tabular_features.unsqueeze(1)
        # 复制表格特征以匹配图像数量 (batch_size, num_images, 64)
        tabular_features = tabular_features.expand(-1, num_images, -1)

        # 计算每个图像的分类得分
        probabilities = []
        for i in range(num_images):
            # 取出第i个图像的特征
            img_feature = image_features[:, i, :]
            # 取出表格特征（所有图像共享同一个表格特征）
            tab_feature = tabular_features[:, i, :]
            # 拼接特征
            combined_feature = torch.cat([img_feature, tab_feature], dim=1)
            # 计算概率
            prob = self.fusion(combined_feature)
            probabilities.append(prob)

        # 堆叠概率
        probabilities = torch.stack(probabilities, dim=1)

        # 对多个图像的概率取平均
        final_prob = torch.mean(probabilities, dim=1)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV3(nn.Module):
    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        top_k=10,
    ):
        """初始化v3模型"""
        super(ROPModelV3, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )

        # 图像重要性预测器
        self.importance_predictor = nn.Sequential(
            nn.Linear(self.image_feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

        # 融合层
        if debug or not use_batch_norm:
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        self.top_k = top_k

    def forward(self, images, tabular_features, image_counts=None):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 如果提供了图像计数，使用实际图像数目
        if image_counts is not None:
            # 限制top_k不超过实际图像数目
            actual_top_k = min(self.top_k, max(image_counts))
        else:
            actual_top_k = min(self.top_k, num_images)

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 预测图像重要性
        importance_scores = self.importance_predictor(image_features)
        # 形状: (batch_size, num_images, 1)

        # 对每个样本，根据重要性得分选择top_k个图像
        topk_indices = torch.topk(importance_scores.squeeze(2), k=actual_top_k, dim=1)[
            1
        ]
        # 形状: (batch_size, actual_top_k)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, 64)
        tabular_features = tabular_features.unsqueeze(1)

        # 计算每个样本的概率
        probabilities = []
        for i in range(batch_size):
            # 获取当前样本的top_k图像特征
            topk_features = image_features[i, topk_indices[i], :]
            # 形状: (actual_top_k, image_feature_dim)

            # 复制表格特征以匹配图像数量
            current_tab_features = tabular_features[i].expand(actual_top_k, -1)
            # 形状: (actual_top_k, 64)

            # 拼接特征
            combined_features = torch.cat([topk_features, current_tab_features], dim=1)
            # 形状: (actual_top_k, image_feature_dim + 64)

            # 计算每个图像的概率
            batch_probabilities = self.fusion(combined_features)
            # 形状: (actual_top_k, 1)

            # 对多个图像的概率取平均
            mean_prob = torch.mean(batch_probabilities)
            probabilities.append(mean_prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0).unsqueeze(1)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV3_5(nn.Module):
    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        top_k=10,
    ):
        """初始化v3.5模型，使用交叉注意力机制进行融合"""
        super(ROPModelV3_5, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )

        # 图像重要性预测器
        self.importance_predictor = nn.Sequential(
            nn.Linear(self.image_feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

        # 交叉注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=self.image_feature_dim + 64,
            num_heads=8,
            dropout=0.5,
        )

        # 输出层
        if debug or not use_batch_norm:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        self.top_k = top_k

    def forward(self, images, tabular_features, image_counts=None):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 如果提供了图像计数，使用实际图像数目
        if image_counts is not None:
            # 限制top_k不超过实际图像数目
            actual_top_k = min(self.top_k, max(image_counts))
        else:
            actual_top_k = min(self.top_k, num_images)

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 预测图像重要性
        importance_scores = self.importance_predictor(image_features)
        # 形状: (batch_size, num_images, 1)

        # 对每个样本，根据重要性得分选择top_k个图像
        topk_indices = torch.topk(importance_scores.squeeze(2), k=actual_top_k, dim=1)[
            1
        ]
        # 形状: (batch_size, actual_top_k)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, 64)
        tabular_features = tabular_features.unsqueeze(1)

        # 计算每个样本的概率
        probabilities = []
        for i in range(batch_size):
            # 获取当前样本的top_k图像特征
            topk_features = image_features[i, topk_indices[i], :]
            # 形状: (actual_top_k, image_feature_dim)

            # 复制表格特征以匹配图像数量
            current_tab_features = tabular_features[i].expand(actual_top_k, -1)
            # 形状: (actual_top_k, 64)

            # 拼接特征
            combined_features = torch.cat([topk_features, current_tab_features], dim=1)
            # 形状: (actual_top_k, image_feature_dim + 64)

            # 使用交叉注意力机制
            # 转置为 (seq_len, batch=1, feature_dim)
            attn_input = combined_features.unsqueeze(1).transpose(0, 1)
            # 形状: (1, actual_top_k, image_feature_dim + 64)

            # 自注意力
            attn_output, _ = self.attention(attn_input, attn_input, attn_input)
            # 形状: (1, actual_top_k, image_feature_dim + 64)

            # 转置回原形状并取平均
            attn_output = attn_output.transpose(0, 1).squeeze(1)
            # 形状: (actual_top_k, image_feature_dim + 64)
            mean_attn_output = torch.mean(attn_output, dim=0)
            # 形状: (image_feature_dim + 64,)

            # 计算最终概率
            prob = self.output(mean_attn_output)
            probabilities.append(prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV4(nn.Module):
    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        num_queries=10,
    ):
        """初始化v4模型，使用注意力机制进行图像特征筛选"""
        super(ROPModelV4, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
            )

        # 定义查询向量
        self.num_queries = num_queries
        self.query_embedding = nn.Embedding(num_queries, self.image_feature_dim)

        # 交叉注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=self.image_feature_dim,
            num_heads=8,
            dropout=0.5,
        )

        # 融合层
        if debug or not use_batch_norm:
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            self.fusion = nn.Sequential(
                nn.Linear(self.image_feature_dim + 64, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

    def forward(self, images, tabular_features, image_counts=None):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)

        # 计算每个样本的概率
        probabilities = []
        for i in range(batch_size):
            # 获取当前样本的图像特征
            current_image_features = image_features[i]
            # 形状: (num_images, image_feature_dim)

            # 生成查询向量
            queries = self.query_embedding(
                torch.arange(self.num_queries, device=current_image_features.device)
            )
            # 形状: (num_queries, image_feature_dim)

            # 使用交叉注意力机制
            # 注意：MultiheadAttention 期望输入形状为 (seq_len, batch_size, embed_dim)
            # 这里 batch_size=1，因为我们是按样本处理的
            attn_input = current_image_features.unsqueeze(
                1
            )  # (num_images, 1, image_feature_dim)
            query_input = queries.unsqueeze(1)  # (num_queries, 1, image_feature_dim)

            # 交叉注意力
            attn_output, _ = self.attention(query_input, attn_input, attn_input)
            # 形状: (num_queries, 1, image_feature_dim)

            # 转置回原形状并取平均
            attn_output = attn_output.squeeze(1)  # (num_queries, image_feature_dim)
            mean_attn_output = torch.mean(attn_output, dim=0)  # (image_feature_dim,)

            # 拼接特征
            combined_feature = torch.cat([mean_attn_output, tabular_features[i]], dim=0)
            # 形状: (image_feature_dim + 64,)

            # 计算最终概率
            prob = self.fusion(combined_feature)
            probabilities.append(prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV4_5(nn.Module):
    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        num_queries=10,
    ):
        """初始化v4.5模型，表格特征参与注意力计算"""
        super(ROPModelV4_5, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, self.image_feature_dim),  # 输出与图像特征维度相同
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, self.image_feature_dim),  # 输出与图像特征维度相同
            )

        # 定义查询向量
        self.num_queries = num_queries
        self.query_embedding = nn.Embedding(num_queries, self.image_feature_dim)

        # 交叉注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=self.image_feature_dim,
            num_heads=8,
            dropout=0.5,
        )

        # 输出层
        if debug or not use_batch_norm:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

    def forward(self, images, tabular_features, image_counts=None):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, image_feature_dim)
        tabular_features = tabular_features.unsqueeze(1)

        # 计算每个样本的概率
        probabilities = []
        for i in range(batch_size):
            # 获取当前样本的图像特征
            current_image_features = image_features[i]
            # 形状: (num_images, image_feature_dim)

            # 获取当前样本的表格特征
            current_tab_features = tabular_features[i]
            # 形状: (1, image_feature_dim)

            # 将表格特征与图像特征拼接
            combined_features = torch.cat(
                [current_image_features, current_tab_features], dim=0
            )
            # 形状: (num_images + 1, image_feature_dim)

            # 生成查询向量
            queries = self.query_embedding(
                torch.arange(self.num_queries, device=combined_features.device)
            )
            # 形状: (num_queries, image_feature_dim)    (10, 512)

            # 使用交叉注意力机制
            # 注意：MultiheadAttention 期望输入形状为 (seq_len, batch_size, embed_dim)
            # 这里 batch_size=1，因为我们是按样本处理的
            attn_input = combined_features.unsqueeze(
                1
            )  # (num_images + 1, 1, image_feature_dim)
            query_input = queries.unsqueeze(1)  # (num_queries, 1, image_feature_dim)

            # 交叉注意力
            attn_output, _ = self.attention(query_input, attn_input, attn_input)
            # 形状: (num_queries, 1, image_feature_dim)

            # 转置回原形状并取平均
            attn_output = attn_output.squeeze(1)  # (num_queries, image_feature_dim)
            mean_attn_output = torch.mean(attn_output, dim=0)  # (image_feature_dim,)

            # 计算最终概率
            prob = self.output(mean_attn_output)
            probabilities.append(prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV4_5_ablation_featurelinearconcat(nn.Module):
    """
    注意力机制消融，替换为普通拼接
    """

    def __init__(
        self,
        tabular_feature_dim,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        num_queries=10,
    ):
        """初始化v4.5模型，表格特征参与注意力计算"""
        super(ROPModelV4_5_ablation_featurelinearconcat, self).__init__()

        # 图像编码器 - 使用更主流的模型
        self.image_encoder_name = image_encoder_name
        if image_encoder_name == "resnet18":
            self.image_encoder = models.resnet18(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet34":
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512
        elif image_encoder_name == "resnet50":
            self.image_encoder = models.resnet50(pretrained=True)
            self.image_feature_dim = 2048
        elif image_encoder_name == "efficientnet_b0":
            self.image_encoder = models.efficientnet_b0(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "efficientnet_b1":
            self.image_encoder = models.efficientnet_b1(pretrained=True)
            self.image_feature_dim = 1280
        elif image_encoder_name == "swin_t":
            # Swin Transformer Tiny
            from torchvision.models import swin_t

            self.image_encoder = swin_t(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "swin_s":
            # Swin Transformer Small
            from torchvision.models import swin_s

            self.image_encoder = swin_s(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-2]
            )
            self.image_feature_dim = 768
        elif image_encoder_name == "vit_b_16":
            # Vision Transformer Base 16
            from torchvision.models import vit_b_16

            self.image_encoder = vit_b_16(pretrained=True)
            # 移除最后的分类头
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
            self.image_feature_dim = 768
        else:
            # 默认使用resnet34
            self.image_encoder = models.resnet34(pretrained=True)
            self.image_feature_dim = 512

        # 移除最后的全连接层
        if hasattr(self.image_encoder, "fc"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )
        elif hasattr(self.image_encoder, "classifier"):
            self.image_encoder = nn.Sequential(
                *list(self.image_encoder.children())[:-1]
            )

        # 表格特征MLP - 升级版本
        if debug or not use_batch_norm:
            # DEBUG模式或指定不使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, self.image_feature_dim),  # 输出与图像特征维度相同
            )
        else:
            # 全量训练时，使用批量归一化层
            self.tabular_mlp = nn.Sequential(
                nn.Linear(tabular_feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, self.image_feature_dim),  # 输出与图像特征维度相同
            )

        # 定义查询向量
        self.num_queries = num_queries
        self.query_embedding = nn.Embedding(num_queries, self.image_feature_dim)

        # 交叉注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=self.image_feature_dim,
            num_heads=8,
            dropout=0.5,
        )

        # 输出层
        if debug or not use_batch_norm:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim, 128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            self.output = nn.Sequential(
                nn.Linear(self.image_feature_dim, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

    def forward(self, images, tabular_features, image_counts=None):
        """前向传播"""
        # 处理图像
        # images shape: (batch_size, num_images, 3, 224, 224)
        batch_size, num_images, c, h, w = images.shape

        # 将图像展平为 (batch_size * num_images, 3, 224, 224)
        images_flat = images.view(-1, c, h, w)

        # 提取图像特征
        image_features = self.image_encoder(images_flat)

        # 处理不同编码器的输出形状
        if self.image_encoder_name in ["swin_t", "swin_s"]:
            # Swin Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        elif self.image_encoder_name in ["vit_b_16"]:
            # Vision Transformer 输出形状: (batch_size * num_images, 768)
            image_features = image_features.view(batch_size, num_images, -1)
        else:
            # 其他编码器（如ResNet、EfficientNet）
            image_features = image_features.view(batch_size, num_images, -1)

        # 处理表格特征
        # tabular_features shape: (batch_size, tabular_feature_dim)
        tabular_features = self.tabular_mlp(tabular_features)
        # 扩展维度以匹配图像特征 (batch_size, 1, image_feature_dim)
        tabular_features = tabular_features.unsqueeze(1)

        # 计算每个样本的概率
        probabilities = []
        for i in range(batch_size):
            # 获取当前样本的图像特征
            current_image_features = image_features[i]
            # 形状: (num_images, image_feature_dim)

            # 获取当前样本的表格特征
            current_tab_features = tabular_features[i]
            # 形状: (1, image_feature_dim)

            # 将表格特征与图像特征拼接
            combined_features = torch.cat(
                [current_image_features, current_tab_features], dim=0
            )
            # 形状: (num_images + 1, image_feature_dim)

            # 生成查询向量
            queries = self.query_embedding(
                torch.arange(self.num_queries, device=combined_features.device)
            )
            # 形状: (num_queries, image_feature_dim)    (10, 512)

            # 使用交叉注意力机制
            # 注意：MultiheadAttention 期望输入形状为 (seq_len, batch_size, embed_dim)
            # 这里 batch_size=1，因为我们是按样本处理的
            attn_input = combined_features.unsqueeze(
                1
            )  # (num_images + 1, 1, image_feature_dim)
            query_input = queries.unsqueeze(1)  # (num_queries, 1, image_feature_dim)

            # 交叉注意力
            # 由于注意力层设置了 batch-first = False （默认）因此此时第一个维度为 L 是正确的
            attn_output, _ = self.attention(query_input, attn_input, attn_input)
            # 形状: (num_queries, 1, image_feature_dim)

            # 转置回原形状并取平均
            attn_output = attn_output.squeeze(1)  # (num_queries, image_feature_dim)
            mean_attn_output = torch.mean(attn_output, dim=0)  # (image_feature_dim,)

            # 计算最终概率
            prob = self.output(mean_attn_output)
            probabilities.append(prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0)

        # 确保输出形状与标签形状匹配
        return final_prob


# ---------------------------------------------------------------------------
# v5 / v5.5: RETFound encoder + padding mask + LayerNorm fusion
# ---------------------------------------------------------------------------


class _TransformerDecoderBlock(nn.Module):
    """Single Pre-LN cross-attention + FFN block."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query, kv, key_padding_mask=None):
        q = self.norm_q(query)
        k = self.norm_kv(kv)
        attn_out, _ = self.attn(
            q, k, k, key_padding_mask=key_padding_mask, need_weights=False
        )
        query = query + attn_out
        query = query + self.ffn(self.norm_ffn(query))
        return query


class _TabularMLP(nn.Module):
    """
    一个简单的 MLP 层用于处理表格向量特征
    """

    def __init__(
        self, in_dim: int, out_dim: int, hidden: int = 256, dropout: float = 0.3
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)


def _build_image_encoder(
    image_encoder_name: str = "retfound",
    retfound_ckpt: str | None = None,
    retfound_pretrained: bool = True,
):
    """Build image encoder and return (module, feature_dim)."""
    if image_encoder_name in ("retfound", "retfound_mae", "RETFound"):
        from models.retfound_backbone import RETFoundEncoder, DEFAULT_CKPT

        ckpt = retfound_ckpt or str(DEFAULT_CKPT)
        encoder = RETFoundEncoder(
            checkpoint_path=ckpt if retfound_pretrained else None,
            pretrained=retfound_pretrained,
        )
        return encoder, encoder.feature_dim

    # Fallbacks for ablation / debugging without RETFound weights
    if image_encoder_name == "resnet34":
        enc = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        feat_dim = 512
        enc = nn.Sequential(*list(enc.children())[:-1], nn.Flatten())
        return enc, feat_dim
    if image_encoder_name == "resnet50":
        enc = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        feat_dim = 2048
        enc = nn.Sequential(*list(enc.children())[:-1], nn.Flatten())
        return enc, feat_dim

    raise ValueError(
        f"Unsupported image_encoder for v5/v5.5: {image_encoder_name}. "
        "Use 'retfound' (recommended), 'resnet34', or 'resnet50'."
    )


def _encode_images_masked(encoder, images, image_mask):
    """
    Encode padded image batch.

    images: (B, N, 3, H, W)
    image_mask: (B, N) bool, True = valid
    returns: (B, N, D)
    """
    b, n, c, h, w = images.shape
    device = images.device
    if image_mask is None:
        image_mask = torch.ones(b, n, dtype=torch.bool, device=device)

    flat = images.view(b * n, c, h, w)
    flat_mask = image_mask.view(b * n)
    feat_dim = None

    # Probe feature dim with a dummy if no valid images (should not happen)
    if flat_mask.any():
        valid_feats = encoder(flat[flat_mask])
        if valid_feats.ndim > 2:
            valid_feats = valid_feats.flatten(1)
        feat_dim = valid_feats.shape[-1]
        out = images.new_zeros(b * n, feat_dim)
        out[flat_mask] = valid_feats
    else:
        # Fallback: run one zero image to get dim
        probe = encoder(flat[:1])
        if probe.ndim > 2:
            probe = probe.flatten(1)
        feat_dim = probe.shape[-1]
        out = images.new_zeros(b * n, feat_dim)

    return out.view(b, n, feat_dim)


def _encode_images_masked_export(encoder, images):
    """
    导出专用：直接编码全部图像，不做任何依赖 mask 取值的分支。

    仅用于 ROPModelV5Export（ONNX / torch.export 静态导出）。
    注意：与 _encode_images_masked 在"所有图像均有效"时输出一致。
    """
    b, n, c, h, w = images.shape
    feats = encoder(images.view(b * n, c, h, w))
    if feats.ndim > 2:
        feats = feats.flatten(1)
    return feats.view(b, n, -1)


def _resolve_image_mask(images, image_counts=None, image_mask=None):
    """
    解析并返回有效图像掩码 (B, N) bool，用于标记每个样本中哪些图像是有效的。

    优先级：
    1. 若提供了 image_mask，直接转成 bool 返回；
    2. 否则若提供了 image_counts，根据每个样本的有效图像数量生成
       （前 image_counts 个位置为 True，其余为 False）；
    3. 若两者都未提供，则默认所有图像均有效，返回全 True 掩码。

    Args:
        images: (B, N, C, H, W) 图像张量，仅用于获取 batch 大小 B 和帧数 N。
        image_counts: (B,) 每个样本的有效图像数量，可选。
        image_mask: (B, N) 已有的有效图像掩码，可选。

    Returns:
        (B, N) bool 张量，True 表示对应图像有效。
    """
    b, n = images.shape[:2]
    device = images.device
    if image_mask is not None:
        return image_mask.bool()
    if image_counts is not None:
        mask = torch.arange(n, device=device).unsqueeze(0) < image_counts.unsqueeze(1)
        return mask
    return torch.ones(b, n, dtype=torch.bool, device=device)


class _LightweightImageScorer(nn.Module):
    """ResNet18 scorer: score all frames cheaply before RETFound top-k.
    为每个图片返回一个 feat 轻量级特征向量和 一个得分值。

    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_dim = 512
        self.backbone = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten())
        self.score_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, images, image_mask):
        """
        images: (B, N, 3, H, W)
        image_mask: (B, N) bool
        returns scores (B, N), feats (B, N, 512)
        """
        b, n, c, h, w = images.shape
        flat = images.reshape(b * n, c, h, w)
        flat_mask = image_mask.reshape(b * n)
        feats = images.new_zeros(b * n, self.feature_dim)
        if flat_mask.any():
            feats[flat_mask] = self.backbone(flat[flat_mask])
        feats = feats.view(b, n, self.feature_dim)
        scores = self.score_head(feats).squeeze(-1)  # (B, N)
        scores = scores.masked_fill(~image_mask, -1e9)
        return scores, feats


class _LightweightImageScorerExport(_LightweightImageScorer):
    """
    导出专用 scorer：与 _LightweightImageScorer 结构完全一致，
    但 forward 直接编码全部图像，不做 `flat_mask.any()` 这种
    依赖数据值的分支（否则 torch.export 无法静态导出）。

    padding 位置的分数仍会被 ~image_mask 置为 -1e9，语义不变。
    """

    def forward(self, images, image_mask):
        b, n, c, h, w = images.shape
        flat = images.reshape(b * n, c, h, w)
        feats = self.backbone(flat)
        feats = feats.view(b, n, self.feature_dim)
        scores = self.score_head(feats).squeeze(-1)  # (B, N)
        scores = scores.masked_fill(~image_mask, -1e9)
        return scores, feats


def _gather_images(images, indices):
    """Gather images by indices. images (B,N,C,H,W), indices (B,K) -> (B,K,C,H,W)."""
    b, _, c, h, w = images.shape
    k = indices.shape[1]
    idx = indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(b, k, c, h, w)
    return torch.gather(images, 1, idx)


def straight_through_topk(
    images, scores, image_mask, top_k: int = 32, tau: float = 1.0
):
    """
    C2: hard top-k image selection in forward; soft weights for backward.

    Returns:
      selected_images: (B, K, 3, H, W)
      selected_mask: (B, K) bool
      soft_w: (B, K) soft weights on selected slots (ST applied later on features)
      indices: (B, K)
    """
    b, n = scores.shape
    valid_counts = image_mask.sum(dim=1).clamp(min=1)

    # 这里的 k 选择逻辑是：取 top_k、n 和 valid_counts.min() 中的最小值，确保不会超过这个批次的每个样本的实际有效图像数量。
    k = int(min(top_k, n, int(valid_counts.min().item())))
    k = max(k, 1)

    topk_vals, indices = torch.topk(scores, k=k, dim=1)
    selected = _gather_images(images, indices)
    selected_mask = torch.gather(image_mask, 1, indices)

    soft_w = torch.softmax(topk_vals / max(tau, 1e-4), dim=1)
    # If some selected slots are invalid (should be rare), zero them
    soft_w = soft_w * selected_mask.float()
    soft_w = soft_w / soft_w.sum(dim=1, keepdim=True).clamp(min=1e-6)

    return selected, selected_mask, soft_w, indices


def _straight_through_topk_export(
    images, scores, image_mask, top_k: int = 32, tau: float = 1.0
):
    """
    导出专用：与 straight_through_topk 逻辑一致，但 k 取静态的
    min(top_k, n)，不读取 image_mask 的取值（`valid_counts.min().item()`），
    否则 torch.export 无法静态导出。

    当所有图像均有效（image_counts == n）时，输出与原始实现完全一致。
    """
    b, n = scores.shape
    k = int(min(top_k, n))
    k = max(k, 1)

    topk_vals, indices = torch.topk(scores, k=k, dim=1)
    selected = _gather_images(images, indices)
    selected_mask = torch.gather(image_mask, 1, indices)

    soft_w = torch.softmax(topk_vals / max(tau, 1e-4), dim=1)
    # If some selected slots are invalid (should be rare), zero them
    soft_w = soft_w * selected_mask.float()
    soft_w = soft_w / soft_w.sum(dim=1, keepdim=True).clamp(min=1e-6)

    return selected, selected_mask, soft_w, indices


class _V5STTopKMixin:
    """Shared ResNet18 scorer + ST top-k + MIL head for v5 / v5.5.
    st 特殊机制，前向使用 top-k 硬选择直通，
    反向使用软圈中 softmax 传递梯度。
    """

    def _init_st_topk(
        self,
        top_k: int = 32,
        tau: float = 1.0,
        mil_weight: float = 0.5,
        dropout: float = 0.1,
    ):
        self.top_k = top_k
        self.tau = tau
        self.mil_weight = mil_weight
        self.scorer = _LightweightImageScorer(dropout=dropout)

        # TODO: 这个 Mil head 是什么的 ？
        self.mil_head = nn.Sequential(
            nn.Linear(self.scorer.feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def set_tau(self, tau: float):
        self.tau = float(tau)

    def _score_and_select(self, images, image_mask):

        # 获取得分和轻量级掩码
        scores, scorer_feats = self.scorer(images, image_mask)

        selected, selected_mask, soft_w, indices = straight_through_topk(
            images, scores, image_mask, top_k=self.top_k, tau=self.tau
        )

        # MIL bag prediction from scorer features (direct supervision for scorer)
        attn = torch.softmax(scores, dim=1)  # pad already -1e9
        bag_feat = (attn.unsqueeze(-1) * scorer_feats).sum(dim=1)
        mil_prob = self.mil_head(bag_feat)

        return selected, selected_mask, soft_w, mil_prob, scores

    # TODO: 这段的机制需要记录
    def _apply_st_to_features(self, feats, soft_w):
        """
        feats: (B, K, D) from RETFound on hard-selected images.
        Forward uses uniform hard weights; backward uses soft_w.
        """
        k = feats.shape[1]
        hard_w = torch.full_like(soft_w, 1.0 / k)
        # Only average over valid selected slots in hard path
        w = hard_w + soft_w - soft_w.detach()
        return feats * w.unsqueeze(-1)


class ROPModelV5(_V5STTopKMixin, nn.Module):
    """
    v5: Lightweight ST top-k selection + RETFound + table-conditioned queries.

    C2: hard top-k images into RETFound; soft weights + MIL loss train the scorer.
    """

    def __init__(
        self,
        tabular_feature_dim: int,  # 表格特征（临床数据）维度
        image_encoder_name: str = "retfound",  # 图像编码器名称
        num_queries: int = 8,  # 解码器可学习查询数量
        num_heads: int = 8,  # Transformer 注意力头数
        dropout: float = 0.1,  # Dropout 比率
        top_k: int = 32,  # 硬选择送入编码器的图像数量（top-k）
        tau: float = 1.0,  # softmax 温度系数（控制软选择锐度）
        mil_weight: float = 0.5,  # MIL（多示例学习）损失权重
        retfound_ckpt: str | None = None,  # RETFound 预训练权重路径
        retfound_pretrained: bool = True,  # 是否加载预训练权重
        **kwargs,  # 其他额外参数（透传）
    ):
        super().__init__()
        self.image_encoder, self.image_feature_dim = _build_image_encoder(
            image_encoder_name,
            retfound_ckpt=retfound_ckpt,
            retfound_pretrained=retfound_pretrained,
        )
        dim = self.image_feature_dim
        self.num_queries = num_queries
        self._init_st_topk(top_k=top_k, tau=tau, mil_weight=mil_weight, dropout=dropout)

        self.tabular_mlp = _TabularMLP(tabular_feature_dim, dim, dropout=dropout)

        # 查询嵌入
        self.query_embed = nn.Embedding(num_queries, dim)

        # 用来计算交叉注意力
        self.decoder = _TransformerDecoderBlock(
            dim, num_heads=num_heads, dropout=dropout
        )

        # MLP 输出层：将解码器输出的特征映射到最终的二分类概率
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, images, tabular_features, image_counts=None, image_mask=None):

        # 首先解析 mask，当数据组成批次时，每个样本的图像数量都不同，因此需要 pad 和 mask
        image_mask = _resolve_image_mask(images, image_counts, image_mask)
        selected, selected_mask, soft_w, mil_prob, _ = self._score_and_select(
            images, image_mask
        )

        image_feats = _encode_images_masked(self.image_encoder, selected, selected_mask)

        # 直通机制权重计算
        image_feats = self._apply_st_to_features(image_feats, soft_w)

        # 表格特征计算
        table_feats = self.tabular_mlp(tabular_features)
        queries = self.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        queries = queries + table_feats.unsqueeze(1)

        key_padding_mask = ~selected_mask
        decoded = self.decoder(queries, image_feats, key_padding_mask=key_padding_mask)
        pooled = decoded.mean(dim=1)
        main_prob = self.output(pooled)
        return main_prob, mil_prob


class ROPModelV5Export(ROPModelV5):
    """
    仅用于 ONNX / torch.export 静态导出的 v5 模型。

    结构与 ROPModelV5 完全一致（子模块、state_dict key 均相同，
    已保存的 v5 权重可直接 load_state_dict(strict=True) 挂上），
    唯一区别是 forward 中不使用任何依赖数据值的控制流：
      - scorer 不读 mask 取值，直接编码全部图像
      - top-k 的 k 取静态 min(top_k, n)
      - 图像编码不读 mask 取值，直接编码全部图像

    注意：当所有图像均有效（image_counts == n）时，输出与原始
    ROPModelV5 完全一致；padding 场景下 top-k 固定为 min(top_k, n)。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 替换为导出友好版 scorer（结构相同，参数可直接复用）
        self.scorer = _LightweightImageScorerExport()

    def forward(self, images, tabular_features, image_counts=None, image_mask=None):
        image_mask = _resolve_image_mask(images, image_counts, image_mask)

        # 1) 轻量 scorer 打分（导出版，无数据依赖分支）
        scores, scorer_feats = self.scorer(images, image_mask)
        # 2) 静态 top-k 选择
        selected, selected_mask, soft_w, _ = _straight_through_topk_export(
            images, scores, image_mask, top_k=self.top_k, tau=self.tau
        )
        # 3) MIL bag 预测（为 scorer 提供直接监督）
        attn = torch.softmax(scores, dim=1)  # pad already -1e9
        bag_feat = (attn.unsqueeze(-1) * scorer_feats).sum(dim=1)
        mil_prob = self.mil_head(bag_feat)

        # 4) RETFound 编码（导出版，直接编码全部图像）
        image_feats = _encode_images_masked_export(self.image_encoder, selected)
        image_feats = self._apply_st_to_features(image_feats, soft_w)

        # 5) 表格条件查询 + 交叉注意力解码
        table_feats = self.tabular_mlp(tabular_features)
        queries = self.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        queries = queries + table_feats.unsqueeze(1)

        key_padding_mask = ~selected_mask
        decoded = self.decoder(queries, image_feats, key_padding_mask=key_padding_mask)
        pooled = decoded.mean(dim=1)
        main_prob = self.output(pooled)
        return main_prob, mil_prob


class ROPModelV5_5(_V5STTopKMixin, nn.Module):
    """
    v5.5: ST top-k + RETFound query aggregation, then late-fuse with table.
    """

    def __init__(
        self,
        tabular_feature_dim: int,
        image_encoder_name: str = "retfound",
        num_queries: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        table_hidden: int = 128,
        top_k: int = 32,
        tau: float = 1.0,
        mil_weight: float = 0.5,
        retfound_ckpt: str | None = None,
        retfound_pretrained: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.image_encoder, self.image_feature_dim = _build_image_encoder(
            image_encoder_name,
            retfound_ckpt=retfound_ckpt,
            retfound_pretrained=retfound_pretrained,
        )
        dim = self.image_feature_dim
        self.num_queries = num_queries
        self._init_st_topk(top_k=top_k, tau=tau, mil_weight=mil_weight, dropout=dropout)

        self.query_embed = nn.Embedding(num_queries, dim)
        self.decoder = _TransformerDecoderBlock(
            dim, num_heads=num_heads, dropout=dropout
        )
        self.tabular_mlp = _TabularMLP(
            tabular_feature_dim, table_hidden, hidden=256, dropout=dropout
        )
        self.output = nn.Sequential(
            nn.LayerNorm(dim + table_hidden),
            nn.Linear(dim + table_hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, images, tabular_features, image_counts=None, image_mask=None):
        image_mask = _resolve_image_mask(images, image_counts, image_mask)
        selected, selected_mask, soft_w, mil_prob, _ = self._score_and_select(
            images, image_mask
        )

        image_feats = _encode_images_masked(self.image_encoder, selected, selected_mask)
        image_feats = self._apply_st_to_features(image_feats, soft_w)

        queries = self.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        key_padding_mask = ~selected_mask
        decoded = self.decoder(queries, image_feats, key_padding_mask=key_padding_mask)
        img_vec = decoded.mean(dim=1)
        tab_vec = self.tabular_mlp(tabular_features)
        fused = torch.cat([img_vec, tab_vec], dim=-1)
        main_prob = self.output(fused)
        return main_prob, mil_prob


if __name__ == "__main__":
    # 测试模型
    model = ROPModelV5(
        tabular_feature_dim=34,  # 表格特征维度为34
        image_encoder_name="retfound",
        num_queries=8,
        top_k=32,
        tau=1.0,
        mil_weight=0.5,
    )

    # 生成随机输入
    batch_size = 2
    num_images = 10
    images = torch.randn(batch_size, num_images, 3, 224, 224)
    tabular_features = torch.randn(batch_size, 34)
    image_counts = torch.tensor([10, 8])

    # 前向传播
    main_prob, mil_prob = model(images, tabular_features, image_counts)

    print(f"输入图像形状: {images.shape}")
    print(f"输入表格特征形状: {tabular_features.shape}")
    print(f"主分支输出概率形状: {main_prob.shape}")
    print(f"主分支输出概率: {main_prob}")
    print(f"MIL分支输出概率形状: {mil_prob.shape}")
    print(f"MIL分支输出概率: {mil_prob}")
