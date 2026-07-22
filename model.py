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


if __name__ == "__main__":
    # 测试模型
    model = ROPModelV4_5_ablation_featurelinearconcat(34)  # 表格特征维度为34

    # 生成随机输入
    batch_size = 2
    num_images = 10
    images = torch.randn(batch_size, num_images, 3, 224, 224)
    tabular_features = torch.randn(batch_size, 34)

    # 前向传播
    output = model(images, tabular_features)

    print(f"输入图像形状: {images.shape}")
    print(f"输入表格特征形状: {tabular_features.shape}")
    print(f"输出概率形状: {output.shape}")
    print(f"输出概率: {output}")
