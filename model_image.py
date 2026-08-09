import torch
import torch.nn as nn
import torchvision.models as models

from model import (
    _TransformerDecoderBlock,
    _V5STTopKMixin,
    _build_image_encoder,
    _encode_images_masked,
    _resolve_image_mask,
)


class ROPModelV4_5_Image(nn.Module):
    def __init__(
        self,
        image_encoder_name="resnet34",
        debug=False,
        use_batch_norm=True,
        num_queries=10,
    ):
        """初始化v4.5模型，仅使用图像作为编码器"""
        super(ROPModelV4_5_Image, self).__init__()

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
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

    def forward(self, images, image_counts=None):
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

            # 计算最终概率
            mean_attn_output = mean_attn_output.unsqueeze(0)
            prob = self.output(mean_attn_output)
            probabilities.append(prob)

        # 堆叠概率
        final_prob = torch.stack(probabilities, dim=0).squeeze(-1)

        # 确保输出形状与标签形状匹配
        return final_prob


class ROPModelV5_Image(_V5STTopKMixin, nn.Module):
    """
    v5 纯图像消融：去掉表格分支。

    保留 ResNet18 ST top-k + RETFound + learnable query 交叉注意力 + MIL 辅助头。
    相对完整 v5，仅移除 tabular_mlp 对 query 的条件化。
    """

    def __init__(
        self,
        image_encoder_name: str = "retfound",
        num_queries: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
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
        self._init_st_topk(
            top_k=top_k, tau=tau, mil_weight=mil_weight, dropout=dropout
        )

        self.query_embed = nn.Embedding(num_queries, dim)
        self.decoder = _TransformerDecoderBlock(
            dim, num_heads=num_heads, dropout=dropout
        )
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, images, image_counts=None, image_mask=None):
        image_mask = _resolve_image_mask(images, image_counts, image_mask)
        selected, selected_mask, soft_w, mil_prob, _ = self._score_and_select(
            images, image_mask
        )

        image_feats = _encode_images_masked(
            self.image_encoder, selected, selected_mask
        )
        image_feats = self._apply_st_to_features(image_feats, soft_w)

        queries = self.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        key_padding_mask = ~selected_mask
        decoded = self.decoder(
            queries, image_feats, key_padding_mask=key_padding_mask
        )
        pooled = decoded.mean(dim=1)
        main_prob = self.output(pooled)
        return main_prob, mil_prob


if __name__ == "__main__":
    # 测试模型
    model = ROPModelV4_5_Image()

    # 生成随机输入
    batch_size = 4
    num_images = 3
    images = torch.randn(batch_size, num_images, 3, 224, 224)

    # 前向传播
    output = model(images)

    print(f"输入图像形状: {images.shape}")
    print(f"输出概率形状: {output.shape}")
    print(f"输出概率: {output}")

    # v5 image smoke (no RETFound weights)
    m5 = ROPModelV5_Image(
        image_encoder_name="resnet34",
        retfound_pretrained=False,
        top_k=2,
        num_queries=4,
    )
    mask = torch.ones(2, 5, dtype=torch.bool)
    main, mil = m5(torch.randn(2, 5, 3, 224, 224), image_mask=mask)
    print(f"v5_image main={main.shape} mil={mil.shape}")
