# ROPModelV5 模型详细文档

> **模型版本**: V5（RETFound + Straight-Through Top-K + 表格条件化 Query 交叉注意力）  
> **应用场景**: 早产儿视网膜病变（ROP）二分类  
> **任务标签**: ROP（0/1）、是否治疗、是否复发  
> **默认配置**: `config_version_1.yaml`

---

## 1. 模型概述

ROPModelV5 是一个**多模态（图像 + 表格）**二分类模型，核心设计思想是：

1. **先筛选后编码**：用轻量 ResNet18 scorer 对所有眼底图像帧打分，只将最重要的 top-k 帧送入重量级 RETFound 编码器，大幅降低显存和计算量。
2. **Straight-Through (ST) 梯度估计**：前向传播执行 hard top-k 选择（不可微），反向传播用 softmax 权重传递梯度，并通过温度 τ 退火使选择逐渐硬化。
3. **MIL 辅助监督**：从 scorer 特征做 bag-level 预测，用 BCE 损失直接训练 scorer 学会判断图像重要性。
4. **表格条件化交叉注意力**：将临床表格特征注入可学习 query，通过 Pre-LN Transformer Decoder 与 top-k 图像特征交互，融合两种模态的信息。

**与 v4.5 的核心区别**：

| | v4.5 | v5 |
|---|---|---|
| 图像编码器 | ResNet34 (512-dim) | RETFound ViT-Large (1024-dim) |
| 图像筛选 | 无，所有帧平等参与注意力 | ResNet18 scorer → hard top-k 选图 |
| 表格融合 | concat 到 image sequence 做交叉注意力 | 表格特征**条件化** query 向量 |
| 辅助损失 | 无 | MIL bag-level BCE 损失 |
| 训练技巧 | 无 | ST 温度退火 (τ: 2.0 → 0.3) |

---

## 2. 整体架构

```mermaid
flowchart TB
    subgraph INPUT["📥 输入"]
        IMG["🖼️ 眼底图像序列<br/>(B, N, 3, 224, 224)"]
        TAB["📊 临床表格特征<br/>(B, 34)"]
        CNT["🔢 图像数量<br/>(B,) int"]
        MSK["🎭 图像掩码<br/>(B, N) bool"]
    end

    subgraph STAGE1["🔍 阶段 1: 轻量级打分 (ResNet18)"]
        SCORER["_LightweightImageScorer<br/>ResNet18 backbone → 512-dim"]
        SCORES["重要性分数<br/>(B, N)"]
        SFEATS["scorer 特征<br/>(B, N, 512)"]
        SCORER --> SCORES
        SCORER --> SFEATS
    end

    subgraph STAGE2["✂️ 阶段 2: Straight-Through Top-K"]
        ST["straight_through_topk<br/>前向: hard top-k<br/>反向: softmax(scores/τ)"]
        SEL_IMG["选中图像<br/>(B, K, 3, 224, 224)"]
        SEL_MSK["选中掩码<br/>(B, K) bool"]
        SOFT_W["soft 权重<br/>(B, K)"]
        ST --> SEL_IMG
        ST --> SEL_MSK
        ST --> SOFT_W
    end

    subgraph STAGE3["🧠 阶段 3: RETFound 编码"]
        RETF["RETFound MAE<br/>ViT-Large (1024-dim)<br/>24 层 · 16 头 · patch=16"]
        IMG_FEATS["图像特征<br/>(B, K, 1024)"]
        ST_APPLY["ST 权重应用<br/>feats × (hard + soft − soft.detach())"]
        RETF --> IMG_FEATS
        IMG_FEATS --> ST_APPLY
    end

    subgraph STAGE4["🔀 阶段 4: 表格特征 & Query 准备"]
        TAB_MLP["_TabularMLP<br/>34 → 256 → 1024"]
        TAB_FEATS["表格特征<br/>(B, 1, 1024)"]
        QUERY["Query 嵌入<br/>(8, 1024)"]
        COND_Q["条件化 Query<br/>(B, 8, 1024)<br/>queries + table_feats"]
        TAB_MLP --> TAB_FEATS
        TAB_FEATS --> COND_Q
        QUERY --> COND_Q
    end

    subgraph STAGE5["🎯 阶段 5: Transformer 解码器"]
        DECODER["_TransformerDecoderBlock<br/>Pre-LN 交叉注意力 + FFN"]
        DEC_OUT["解码特征<br/>(B, 8, 1024)"]
        DECODER --> DEC_OUT
    end

    subgraph STAGE6["📤 阶段 6: 输出"]
        POOL["Mean Pooling<br/>(B, 1024)"]
        HEAD["分类头<br/>LN → 1024→128→GELU→Dropout→128→1→Sigmoid"]
        MAIN["主输出 main_prob<br/>(B, 1)"]
        POOL --> HEAD --> MAIN
    end

    subgraph STAGE_MIL["🎓 辅助 MIL 头"]
        MIL_ATTN["Attention Pooling<br/>softmax(scores) · scorer_feats"]
        MIL_BAG["bag 特征<br/>(B, 512)"]
        MIL_HEAD["MIL 头<br/>512→128→GELU→Dropout→128→1→Sigmoid"]
        MIL_OUT["MIL 输出 mil_prob<br/>(B, 1)"]
        MIL_ATTN --> MIL_BAG --> MIL_HEAD --> MIL_OUT
    end

    subgraph LOSS["📉 损失函数"]
        MAIN_LOSS["BCE(main_prob, label)"]
        MIL_LOSS["0.5 × BCE(mil_prob, label)"]
        TOTAL["Total Loss"]
        MAIN_LOSS --> TOTAL
        MIL_LOSS --> TOTAL
    end

    IMG --> SCORER
    MSK --> SCORER
    SCORES --> ST
    SFEATS --> MIL_ATTN
    SCORES --> MIL_ATTN
    CNT --> ST
    MSK --> ST
    SEL_IMG --> RETF
    SEL_MSK --> DECODER
    SOFT_W --> ST_APPLY
    ST_APPLY --> DECODER
    TAB --> TAB_MLP
    COND_Q --> DECODER
    DEC_OUT --> POOL
    MAIN --> MAIN_LOSS
    MIL_OUT --> MIL_LOSS
```

---

## 3. 输入详解

模型接收 **4 种输入**，由 `data_loader_padding.py` 中的 `collate_fn_padding` 构建。

### 3.1 `images` — 眼底图像序列

| 属性 | 值 |
|------|-----|
| 形状 | `(B, N, 3, 224, 224)` |
| 类型 | `torch.FloatTensor` |
| 含义 | B 个样本，每个样本 N 张眼底彩照（零填充到 batch 内最大帧数） |
| 预处理 | resize 224×224 → 标准化 (ImageNet stats) → 可选降噪 |
| 填充 | 不足 N 帧的样本用全零张量填充末尾 |

### 3.2 `tabular_features` — 临床表格特征

| 属性 | 值 |
|------|-----|
| 形状 | `(B, 34)` |
| 类型 | `torch.FloatTensor` |
| 含义 | 34 维结构化临床特征（如孕周、出生体重、检查时间等） |
| 来源 | GDPH/ZJH 的 CSV 表格数据经预处理（编码、归一化）后得到 |
| 注意 | **标签列（ROP/是否治疗/是否复发）已从输入中移除**，仅作为预测目标 |

### 3.3 `image_counts` — 每样本实际图像数

| 属性 | 值 |
|------|-----|
| 形状 | `(B,)` |
| 类型 | `torch.LongTensor` |
| 含义 | 每个样本**未填充前**的真实图像帧数 |

### 3.4 `image_mask` — 图像有效性掩码

| 属性 | 值 |
|------|-----|
| 形状 | `(B, N)` |
| 类型 | `torch.BoolTensor` |
| 含义 | `True` = 该位置是真实图像，`False` = 填充占位 |
| 用途 | Scorer 将 mask=False 位置的分数置为 −∞（排除在 top-k 之外）；Decoder 的 key_padding_mask 跳过填充位置 |

---

## 4. 模块详解

### 4.0 超参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k` | 16 (配置)/32 (README) | 送入 RETFound 的图像帧数 |
| `num_queries` | 8 | 可学习 query 向量个数 |
| `num_heads` | 8 | 交叉注意力头数 |
| `dropout` | 0.1 | Decoder 和 MLP 中的 dropout |
| `mil_loss_weight` | 0.5 | MIL 辅助损失权重 |
| `tau_start` | 2.0 | ST 温度初始值 |
| `tau_end` | 0.3 | ST 温度终止值 |
| `lr` | 5e-5 | 学习率 |
| `epochs` | 20 | 训练轮数 |
| `batch_size` | 1 | 批次大小（变长图像不可合并） |

---

### 4.1 `_LightweightImageScorer` — 轻量图像打分器

```mermaid
flowchart LR
    subgraph SCORER["_LightweightImageScorer"]
        direction TB
        IMG_IN["输入图像<br/>(B×N, 3, 224, 224)"]
        BACKBONE["ResNet18<br/>(pretrained, 去 FC)<br/>输出: (B×N, 512)"]
        SCORE_HEAD["Score Head<br/>Linear(512→128) + GELU + Dropout(0.1)<br/>Linear(128→1)"]
        SCORE_OUT["得分 scores<br/>(B, N)"]
        FEAT_OUT["特征 feats<br/>(B, N, 512)"]
        IMG_IN --> BACKBONE
        BACKBONE --> SCORE_HEAD --> SCORE_OUT
        BACKBONE --> FEAT_OUT
    end
```

| 属性 | 说明 |
|------|------|
| **作用** | 用轻量网络对所有 N 帧图像打分，输出每帧的"重要性"分数，为后续 top-k 筛选提供依据 |
| **骨干网络** | ResNet18（ImageNet 预训练），移除最后的 FC + AvgPool，保留到 `Flatten()` |
| **特征维度** | 512 |
| **参数量** | ~11M（远小于 RETFound 的 ~304M） |
| **输入** | `(B×N, 3, 224, 224)` — 所有图像展平 |
| **输出 1** `scores` | `(B, N)` — 每帧的重要性分数（mask=False 位置被置为 −1e9） |
| **输出 2** `feats` | `(B, N, 512)` — 每帧的中间特征（供 MIL 头使用） |

> **设计意图**：先用小模型粗筛，再用大模型精细编码。类似于 two-stage retrieval 的粗排→精排思想。

---

### 4.2 Straight-Through Top-K 选择

```mermaid
flowchart TB
    subgraph ST["straight_through_topk"]
        direction TB
        SCORE_IN["scores (B, N)<br/>mask=False → −1e9"]
        VALID["valid_counts = image_mask.sum(dim=1)"]
        K_CALC["k = min(top_k, N, min(valid_counts))"]
        HARD["🔒 前向: torch.topk(scores, k=k)<br/>→ indices (B, K)"]
        GATHER["_gather_images(images, indices)<br/>→ selected_images (B, K, 3, 224, 224)<br/>→ selected_mask (B, K) bool"]
        SOFT["🔓 反向: soft_w = softmax(topk_vals / τ)<br/>→ (B, K) soft 权重"]
        ST_COMBINE["梯度桥接:<br/>forward 用 hard (1/K uniform)<br/>backward 用 soft_w"]
        GATHER --> ST_COMBINE
        SOFT --> ST_COMBINE
    end
```

| 属性 | 说明 |
|------|------|
| **作用** | 从 N 帧中选出最重要的 K 帧送入 RETFound；前向不可微，反向用 softmax 近似梯度 |
| **前向路径** | `torch.topk(scores, k)` → 按重要性分数取前 K 个索引 → `torch.gather` 收集图像和掩码 |
| **反向路径** | `softmax(scores/τ)` 计算 soft 权重 → 在 RETFound 特征上应用 `w = hard + soft − soft.detach()` 使梯度流经 soft 分支 |
| **k 的计算** | `k = min(top_k, N, min_valid_count)`，确保不超过实际有效图像数 |
| **温度 τ** | 训练过程中从 2.0 线性退火到 0.3，τ 越大 softmax 越均匀（探索），τ 越小越接近 one-hot（利用） |

> **为什么用 ST？**  
> `topk` 操作不可微，无法端到端训练 scorer。ST 估计器在前向用 hard 选择保证推理行为正确，在反向用可微的 softmax 近似传递梯度。温度退火让模型从"均匀探索"逐渐过渡到"确定选择"。

---

### 4.3 RETFound 编码器

```mermaid
flowchart TB
    subgraph RETF["RETFoundEncoder"]
        direction TB
        RETF_IN["选中图像<br/>(B×K, 3, 224, 224)"]
        PATCH["Patch Embedding<br/>patch_size=16, 196 patches"]
        POS["+ Position Embedding<br/>(可学习的 1D pos embed)"]
        BLOCKS["24× Transformer Block<br/>embed_dim=1024<br/>num_heads=16<br/>mlp_ratio=4<br/>LayerNorm eps=1e-6"]
        GAP["Global Average Pooling<br/>(不含 CLS token)"]
        FC_NORM["fc_norm<br/>(LayerNorm)"]
        RETF_OUT["图像特征<br/>(B, K, 1024)"]
        RETF_IN --> PATCH --> POS --> BLOCKS --> GAP --> FC_NORM --> RETF_OUT
    end
```

| 属性 | 说明 |
|------|------|
| **作用** | 对 scorer 选出的 top-k 帧进行高质量视觉特征编码 |
| **架构** | ViT-Large（MAE 自监督预训练），基于 [RETFound](https://github.com/rmaphoh/RETFound) 官方权重 |
| **输入尺寸** | 224 × 224 |
| **Patch 大小** | 16 × 16，共 196 个 patch |
| **嵌入维度** | 1024 |
| **Transformer 层数** | 24 |
| **注意力头数** | 16 |
| **MLP 扩展比** | 4（FFN 中间维度 = 4096） |
| **池化方式** | Global Average Pooling（不含 CLS token，取所有 patch 均值） |
| **参数量** | ~304M |
| **预训练数据** | 904,170 张眼底彩照（nature CFP） |
| **权重文件** | `models/RETFound_mae_natureCFP.pth`（需 HuggingFace gated access） |

> **⚠️ 注意**：RETFound 对输入图像质量敏感，训练前需对图像做降噪预处理（`--use_denoise true`）。

---

### 4.4 `_TabularMLP` — 表格特征投影

```mermaid
flowchart LR
    TAB_IN["表格特征<br/>(B, 34)"] --> L1["Linear(34→256)"] --> LN1["LayerNorm(256)"] --> GELU1["GELU"] --> DO1["Dropout(0.1)"] --> L2["Linear(256→1024)"] --> LN2["LayerNorm(1024)"] --> TAB_OUT["表格特征<br/>(B, 1024)"]
```

| 属性 | 说明 |
|------|------|
| **作用** | 将 34 维临床表格特征投影到与图像特征相同的 1024 维空间 |
| **结构** | Linear → LayerNorm → GELU → Dropout(0.1) → Linear → LayerNorm |
| **输入** | `(B, 34)` |
| **输出** | `(B, 1024)` |
| **设计考量** | 输出维度与 RETFound 对齐（1024），使表格特征可直接与图像特征在同一空间交互 |

---

### 4.5 Query 嵌入与表格条件化

```mermaid
flowchart LR
    Q_EMB["query_embed<br/>nn.Embedding(8, 1024)"] --> Q["queries<br/>(8, 1024)"]
    Q --> EXPAND["expand<br/>(B, 8, 1024)"]
    TAB_F["table_feats<br/>(B, 1024)"] --> UNSQ["unsqueeze(1)<br/>(B, 1, 1024)"]
    EXPAND --> ADD["+"]
    UNSQ --> ADD
    ADD --> COND_Q["条件化 Query<br/>(B, 8, 1024)"]
```

| 属性 | 说明 |
|------|------|
| **作用** | 生成一组可学习的 query 向量，并用表格特征对其"条件化" |
| **Query 个数** | 8 |
| **Query 维度** | 1024 |
| **条件化方式** | 逐元素相加：`queries + table_feats.unsqueeze(1)` |
| **含义** | 8 个 query 类似于 DETR 中的 object queries，每个 query 学习问一种不同类型的问题（如"有没有病变特征？""病变严重吗？"）；加上表格特征后，query 被临床上下文"偏置"，使注意力更关注与患者临床状况相关的图像区域 |

---

### 4.6 `_TransformerDecoderBlock` — Transformer 解码器

```mermaid
flowchart TB
    subgraph DECODER["_TransformerDecoderBlock (Pre-LN)"]
        direction TB
        Q_IN["Query (B, 8, 1024)"]
        KV_IN["Image Feats (B, K, 1024)"]
        MASK_IN["key_padding_mask (B, K)"]

        subgraph CA["交叉注意力子层"]
            NORM_Q["LayerNorm"] --> Q_NORM["q_norm"]
            NORM_KV["LayerNorm"] --> KV_NORM["kv_norm"]
            Q_NORM --> ATTN["MultiheadAttention<br/>heads=8, dropout=0.1<br/>q=queries, kv=image_feats"]
            KV_NORM --> ATTN
            MASK_IN --> ATTN
            ATTN --> RES1["+ residual"]
        end

        subgraph FFN["前馈网络子层"]
            NORM_FFN["LayerNorm"] --> L1["Linear(1024→4096)"] --> GELU["GELU"] --> DO["Dropout(0.1)"] --> L2["Linear(4096→1024)"] --> DROP["Dropout(0.1)"] --> RES2["+ residual"]
        end

        Q_IN --> NORM_Q
        Q_IN --> RES1
        KV_IN --> NORM_KV
        RES1 --> NORM_FFN
        RES1 --> RES2
        RES2 --> DEC_OUT["输出<br/>(B, 8, 1024)"]
    end
```

| 属性 | 说明 |
|------|------|
| **作用** | 让条件化 query 通过交叉注意力从图像特征中"提取"相关信息 |
| **架构** | Pre-LN 风格（LayerNorm 在前）的单层 Transformer Decoder |
| **交叉注意力** | Query 来自条件化 query 向量，Key/Value 来自 RETFound 编码的 top-k 图像特征。使用 `key_padding_mask` 屏蔽填充帧 |
| **注意力头数** | 8 |
| **FFN 中间维度** | 4096（4× 扩展） |
| **Dropout** | 0.1 |
| **残差连接** | 每个子层后均有残差连接 |

> **Pre-LN vs Post-LN**：Pre-LN 将 LayerNorm 放在子层之前（而非之后），训练更稳定，无需 warmup。

---

### 4.7 分类输出头

```mermaid
flowchart LR
    DEC_OUT["decoder 输出<br/>(B, 8, 1024)"] --> POOL["Mean Pooling<br/>dim=1 → (B, 1024)"] --> LN["LayerNorm(1024)"] --> L1["Linear(1024→128)"] --> GELU["GELU"] --> DO["Dropout(0.1)"] --> L2["Linear(128→1)"] --> SIG["Sigmoid"] --> MAIN["main_prob<br/>(B, 1)"]
```

| 属性 | 说明 |
|------|------|
| **作用** | 将 8 个 query 的聚合特征映射为最终的二分类概率 |
| **池化** | 对 8 个 query 做 mean pooling，得到单一 1024 维向量 |
| **结构** | LayerNorm → Linear(1024→128) → GELU → Dropout(0.1) → Linear(128→1) → Sigmoid |
| **输出** | `main_prob ∈ [0, 1]`，表示样本属于正类的概率（ROP=1 / 需要治疗 / 复发） |

---

### 4.8 MIL 辅助头

```mermaid
flowchart LR
    SCORES["scores (B, N)"] --> ATTN["softmax<br/>(B, N) 注意力权重"]
    FEATS["scorer feats<br/>(B, N, 512)"] --> WEIGHTED["加权求和<br/>Σ(attn_i · feat_i)"]
    ATTN --> WEIGHTED
    WEIGHTED --> BAG["bag 特征<br/>(B, 512)"]
    BAG --> L1["Linear(512→128)"] --> GELU["GELU"] --> DO["Dropout(0.1)"] --> L2["Linear(128→1)"] --> SIG["Sigmoid"] --> MIL_OUT["mil_prob<br/>(B, 1)"]
```

| 属性 | 说明 |
|------|------|
| **作用** | 利用 scorer 特征做 bag-level 预测，提供直接梯度信号训练 scorer |
| **核心思想** | 多实例学习（MIL）：将每帧视为一个"实例"，整个样本是一个"bag"。通过注意力池化聚合所有实例特征，预测 bag 标签 |
| **注意力权重** | 直接用 scorer 的分数做 softmax（`softmax(scores)`） |
| **bag 特征** | scorer 特征的注意力加权和，维度 512 |
| **MIL 头** | Linear(512→128)→GELU→Dropout(0.1)→Linear(128→1)→Sigmoid |
| **输出** | `mil_prob ∈ [0, 1]`，bag 级别的 ROP 预测概率 |
| **仅训练时使用** | 推理时不计算 MIL 输出 |

> **为什么需要 MIL 头？**  
> ST top-k 的 soft 梯度路径较长（scores → softmax → topk_features → RETFound → decoder → output → loss），且 τ 退火导致后期梯度变弱。MIL 头直接从 scorer 特征接 BCE 损失，提供**短路径、强信号**的梯度，帮助 scorer 快速学会区分重要和不重要的帧。

---

## 5. 前向传播全流程

以下以 **单样本（B=1）、N=20 帧图像、k=16** 为例，逐步追踪张量形状变化。

```mermaid
flowchart TD
    A["📥 输入<br/>images: (1, 20, 3, 224, 224)<br/>tabular: (1, 34)<br/>image_counts: (1,)<br/>image_mask: (1, 20)"] 
    --> B["🔍 Scorer: ResNet18<br/>flat: (20, 3, 224, 224)<br/>→ scores: (1, 20)<br/>→ scorer_feats: (1, 20, 512)"]
    B --> C["✂️ ST Top-K (k=16)<br/>indices: (1, 16)<br/>selected_images: (1, 16, 3, 224, 224)<br/>selected_mask: (1, 16)<br/>soft_w: (1, 16)"]
    C --> D["🧠 RETFound<br/>flat selected: (16, 3, 224, 224)<br/>→ image_feats: (1, 16, 1024)"]
    D --> E["🔀 ST 权重应用<br/>feats × (1/16 + soft_w − soft_w.detach())<br/>→ image_feats: (1, 16, 1024)"]
    A --> F["📊 Table MLP<br/>tabular (1, 34)<br/>→ table_feats: (1, 1024)"]
    F --> G["🎯 Query 条件化<br/>queries (8, 1024) expand → (1, 8, 1024)<br/>+ table_feats (1, 1, 1024)<br/>→ cond_queries: (1, 8, 1024)"]
    E --> H["🎯 Decoder 交叉注意力<br/>q=cond_queries, kv=image_feats<br/>key_padding_mask=~selected_mask<br/>→ decoded: (1, 8, 1024)"]
    G --> H
    H --> I["📤 Mean Pooling<br/>(1, 1024)<br/>→ 分类头<br/>→ main_prob: (1, 1)"]
    B --> J["🎓 MIL 头<br/>attn=softmax(scores) (1, 20)<br/>bag=Σ(attn_i · feat_i) (1, 512)<br/>→ MIL head<br/>→ mil_prob: (1, 1)"]
    I --> K["📉 主损失: BCE(main_prob, label)"]
    J --> L["📉 MIL 损失: 0.5 × BCE(mil_prob, label)"]
    K --> M["Total Loss"]
    L --> M
```

### 逐步形状追踪表

| 步骤 | 操作 | 输出张量 | 形状 |
|------|------|----------|------|
| 0 | 输入 | `images` | `(1, 20, 3, 224, 224)` |
| 0 | 输入 | `tabular_features` | `(1, 34)` |
| 0 | 输入 | `image_counts` | `(1,)` |
| 0 | 输入 | `image_mask` | `(1, 20)` |
| 1 | Scorer 展平 | `images_flat` | `(20, 3, 224, 224)` |
| 2 | ResNet18 backbone | `scorer_feats_flat` | `(20, 512)` |
| 3 | Scorer 重排 | `scorer_feats` | `(1, 20, 512)` |
| 4 | Score head | `scores` | `(1, 20)` |
| 5 | Mask 无效位置 | `scores[~mask] = -1e9` | `(1, 20)` |
| 6 | Top-k (k=16) | `indices` | `(1, 16)` |
| 7 | 收集图像 | `selected_images` | `(1, 16, 3, 224, 224)` |
| 8 | 收集掩码 | `selected_mask` | `(1, 16)` |
| 9 | Soft 权重 | `soft_w = softmax(topk_vals/τ)` | `(1, 16)` |
| 10 | RETFound 展平 | `selected_flat` | `(16, 3, 224, 224)` |
| 11 | RETFound 编码 | `image_feats_flat` | `(16, 1024)` |
| 12 | RETFound 重排 | `image_feats` | `(1, 16, 1024)` |
| 13 | ST 权重应用 | `image_feats_weighted` | `(1, 16, 1024)` |
| 14 | Table MLP | `table_feats` | `(1, 1024)` |
| 15 | Table unsqueeze | `table_feats` | `(1, 1, 1024)` |
| 16 | Query embed | `queries` | `(1, 8, 1024)` |
| 17 | Query 条件化 | `cond_queries` | `(1, 8, 1024)` |
| 18 | Decoder 交叉注意力 | `decoded` | `(1, 8, 1024)` |
| 19 | Mean pooling | `pooled` | `(1, 1024)` |
| 20 | 分类头 | `main_prob` | `(1, 1)` |
| — | (并行) MIL 注意力 | `attn = softmax(scores)` | `(1, 20)` |
| — | (并行) MIL bag 特征 | `bag_feat` | `(1, 512)` |
| — | (并行) MIL 头 | `mil_prob` | `(1, 1)` |

---

## 6. 损失函数与训练

### 6.1 损失函数

$$
\mathcal{L}_{\text{total}} = \underbrace{\text{BCE}(\hat{y}_{\text{main}}, y)}_{\text{主分类损失}} + \underbrace{\lambda_{\text{mil}} \cdot \text{BCE}(\hat{y}_{\text{mil}}, y)}_{\text{MIL 辅助损失}}
$$

其中：

| 符号 | 含义 | 值 |
|------|------|-----|
| $\hat{y}_{\text{main}}$ | 主输出概率（经 RETFound + Decoder + 分类头） | `(B, 1)` |
| $\hat{y}_{\text{mil}}$ | MIL 辅助输出概率（经 scorer 特征 + MIL 头） | `(B, 1)` |
| $y$ | 真实标签（0 或 1） | `(B,)` |
| $\lambda_{\text{mil}}$ | MIL 损失权重 | **0.5** |
| BCE | 二分类交叉熵 | `nn.BCELoss()` |

### 6.2 温度退火策略

ST top-k 的 softmax 温度 $\tau$ 在训练过程中线性退火：

$$\tau(t) = \tau_{\text{start}} + (\tau_{\text{end}} - \tau_{\text{start}}) \cdot \frac{t}{E-1}$$

| 参数 | 值 | 说明 |
|------|-----|------|
| $\tau_{\text{start}}$ | 2.0 | 训练开始时温度高，softmax 接近均匀分布 → scorer 自由探索 |
| $\tau_{\text{end}}$ | 0.3 | 训练结束时温度低，softmax 接近 one-hot → scorer 确定选择 |
| $t$ | 0, 1, …, E−1 | 当前 epoch 序号 |
| $E$ | 20 | 总 epoch 数 |

退火曲线示意：

```
τ
2.0 ┤╲
    │  ╲
1.2 ┤    ╲
    │      ╲
0.3 ┤        ╲_____
    └────────────────
     epoch 0  →  epoch 19
```

### 6.3 训练超参数汇总

| 参数 | 值 | 来源 |
|------|-----|------|
| Batch size | 1 | `config_version_1.yaml` → `train.batch_size` |
| Learning rate | 5e-5 | `config_version_1.yaml` → `train.lr` |
| 优化器 | Adam | `train.py` 默认 |
| 学习率调度 | CosineAnnealingLR | `train.py` |
| Epochs | 20 | `config_version_1.yaml` → `train.epochs` |
| Top-K | 16 | `config_version_1.yaml` → `model.top_k` |
| MIL 权重 | 0.5 | `config_version_1.yaml` → `model.mil_loss_weight` |
| τ start | 2.0 | `config_version_1.yaml` → `model.tau_start` |
| τ end | 0.3 | `config_version_1.yaml` → `model.tau_end` |

### 6.4 参数组与优化器

通过 `train.py` 中 `_build_optimizer` 构建（略），通常：

- **RETFound 参数**：较低学习率（预训练权重已良好）
- **Scorer + Decoder + MLP + Heads**：标准学习率 5e-5

---

## 7. 推理与评估

### 7.1 推理模式

```mermaid
flowchart LR
    TEST_IMG["images + tabular<br/>+ image_mask"] --> SC["Scorer"] --> ST["hard top-k<br/>(τ 无影响)"] --> RETF["RETFound"] --> DEC["Decoder"] --> HEAD["分类头"] --> PROB["main_prob<br/>(B, 1)"]
```

推理时：

1. **不计算 MIL 输出**：`mil_prob` 仅训练时使用，推理时模型仅返回 `main_prob`
2. **τ 无影响**：前向传播始终使用 hard top-k（等权重平均），τ 仅在反向传播中起作用
3. **不需要 image_counts**：通过 `image_mask` 即可确定有效帧

### 7.2 评估指标

使用 `test_model.py` 中的 `calculate_metrics()`：

| 指标 | 计算方式 |
|------|----------|
| **AUC** | `sklearn.metrics.roc_auc_score(y_true, y_score)` |
| **最佳阈值** | 基于 F1 分数最大化：$\text{threshold}^* = \arg\max_t \text{F1}(t)$ |
| **Accuracy** | `accuracy_score(y_true, y_pred_best)` |
| **Precision** | `precision_score(y_true, y_pred_best)` |
| **Recall (Sensitivity)** | `recall_score(y_true, y_pred_best)` |
| **F1 Score** | `f1_score(y_true, y_pred_best)` |
| **ROC 曲线** | `plot_and_save_roc_curve()` 绘制并保存 |

### 7.3 测试命令示例

```bash
# V5 模型内部测试（GDPH 验证集）
uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（内部测试）"

# V5 模型外部测试（ZJH 测试集 / SFY 外部数据）
uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（外部测试）"
```

---

## 8. 关键设计总结

| 设计要素 | 说明 |
|----------|------|
| **两阶段筛选** | Scorer (ResNet18, ~11M) 粗筛 → RETFound (ViT-Large, ~304M) 精编码，大幅降低显存 |
| **ST 梯度估计** | 解决 top-k 不可微问题，τ 退火平衡探索与利用 |
| **MIL 辅助损失** | 短路径梯度直接训练 scorer，使图像重要性学习更高效 |
| **表格条件化 Query** | 临床特征不直接 concat 到图像序列，而是作为 query 偏置，减少序列长度且更有指向性 |
| **Pre-LN Decoder** | 训练更稳定，无需学习率 warmup |
| **变长批处理** | Padding + mask 机制支持不同样本有不同数量图像帧 |

---

## 9. 相关文件索引

| 文件 | 作用 |
|------|------|
| `model.py` | ROPModelV5 及所有子模块定义 |
| `models/retfound_backbone.py` | RETFound ViT-Large 编码器封装 |
| `models/download_retfound.py` | RETFound 权重下载脚本 |
| `data_loader_padding.py` | 变长图像 padding collate 与 DataLoader |
| `data_loader.py` | 基础 ROPDataset 定义 |
| `train.py` | 训练器（含 ST tau 退火、MIL 损失组装） |
| `test_model.py` | 测试与评估指标计算 |
| `config_version_1.yaml` | V5 模型超参数配置文件 |
| `visual/heatmap_v5.py` | V5 模型 Grad-CAM + 注意力可视化 |
| `visual/decoder_attn.py` | Decoder 交叉注意力权重可视化 |
