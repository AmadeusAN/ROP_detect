# 项目描述

## 项目环境描述

该项目使用 uv 进行配置，所有的依赖管理，脚本运行都要使用 uv 进行，例如 `uv pip`, `uv run`, `uv add` 等命令。
在训练模型时，使用 `nvidia-smi` 查看 GPU 占用情况，确保有足够的显存。

## 数据集相关

原始数据集路径：`/public/med/ROP/raw_dataset`
通过符号链接的数据集路径：`raw_dataset`

数据集包括 GDPH 和 ZJH 两个医院的数据集，
其中 GDPH 需要用到的是：

- 图像：raw_dataset/GDPH/广东省人民医院ROP数据1101
- 表格数据：raw_dataset/GDPH/ROP_GDPH_woEmpty20251101.csv

ZJH 里面仅有一个图像和表格数据需要用到。

### 数据集组成部分

一个样本，包含一系列图像和对应的表格信息，其中可以在图像目录中，依据子目录的文件夹名一一对应，

- 例如 GDPH 的图像文件夹下的子目录名称一般由 `<姓名 ID 时间>` 组成。其中姓名的姓和名之间还可能有空格。根据这三个信息，可以在表格数据中找到唯一对应的一行。
- 而 ZJH 的图像文件夹下的子目录名称一般由 `<ID 时间>` 组成。根据这两个信息，可以在表格数据中找到唯一对应的一行。

对于表格数据，其中的 `ROP 分区 分期 Plus(O=无、1=有、2=AP-ROP）是否治疗，是否复发` 是需要预测的标签，在不同阶段，会使用不同的标签作为最终的二分类指标，其他用于预测标签暂时不考虑，但是在处理数据时，一定不能将这些标签放在模型的输入部分。

第一阶段仅使用 ROP 作为预测标签，
第二阶段使用 `是否治疗` 作为预测的标签。

ROP 只有0，1，因此这是二分类任务。

### 表格数据处理须知:

1. csv 文件中一个人对应一个 ID，可能是住院号，但是可能有多个检查时间。例如：

```csv
翁辰星,P1007578,20211206,1,2.0,3.0,1.0
林子晗,P1011423,20211202,1,2.0,2.0,0.0
,P1011423,20211216,1,,,
,P1011423,20220113,1,,,
```

注意，当一个人有多个检查时间时，往往只有第一个检查时间那一行包含了其他的诊断信息，而其他行仅包含。ID，时间和 ROP 标签，其他列为空，在处理数据集的时候，一定需要将瞳一个人（ID）的其他表格信息复制到这些空缺的列。

1. GDPH 和 ZJH 的表格数据的列名不一定完全相同，可能 ZJH 里面缺少了一些标签列（但是预测的 ROP 列是有的所以这个不影响）其他列名可能存在不一致的地方，但是需要通过映射统一。



### 数据集格式

因此最终可以获得一个 样例：图像列表-表格数据 的数据集，目前阶段，使用 GDPH 的数据作为训练集和验证集，使用 ZJH 的数据作为测试集。

# 模型相关

### v5 / v5.5（RETFound + Straight-Through Top-K）

- **v5**：ResNet18 对全部图像打分 → **硬 top-k** 送入 RETFound → 表格条件化 query 交叉注意力分类
- **v5.5**：同样 ST top-k 选图；query 聚合图像特征后再与表格 late fusion
- **C2 端到端**：前向硬选 top-k 真图；反传用 soft 权重（温度 `tau`）+ **MIL 辅助损失**训练 scorer
- 变长 batch：`data_loader_padding.py`（`max_images=None`，保留全部帧给 scorer；RETFound 只看 top-k）
- 编码器默认 [RETFound](https://github.com/rmaphoh/RETFound) MAE natureCFP（眼底彩照）

流程示意：

```text
全部图像 (N, pad+mask)
  → ResNet18 scorer → scores
  → hard top-k (默认 32)  [forward]
  → RETFound + v5/v5.5 融合 → 主分类
  → MIL(attention on scorer feats) → 辅助损失
  ← soft ST 权重反传到 scorer
```

`config_version_1.yaml` 中相关项：

```yaml
model:
  top_k: 32
  mil_loss_weight: 0.5
  tau_start: 2.0   # 训练过程退火到 tau_end
  tau_end: 0.3
```

权重需自行申请 HuggingFace gated access 后下载到 `models/`：

```bash
# 1) https://huggingface.co/YukunZhou/RETFound_mae_natureCFP 申请权限
# 2) huggingface-cli login
# 3) 若直连失败：export HF_ENDPOINT=https://hf-mirror.com
uv run python models/download_retfound.py
```

训练（version_1 / ROP 标签，建议 `batch_size: 1`）：

```bash
# 先 debug 确认通路
uv run python train.py --debug true --config config_version_1.yaml \
  --save_dir weight_dir/tmp/models_v5_version_1_debug \
  --model v5 --image_encoder retfound --gpu 3 --use_denoise false

# 正式训练 v5
uv run python train.py --debug false --config config_version_1.yaml \
  --save_dir weight_dir/models_v5_version_1_e20 \
  --model v5 --image_encoder retfound --gpu 3 --use_denoise false

# 继续训练
uv run python train.py --debug false \
  --config config_version_1.yaml \
  --save_dir weight_dir/models_v5_version_1_e20 \
  --model v5 --image_encoder retfound --gpu 3 \
  --use_denoise false \
  --retfound_pretrained false \
  --resume weight_dir/models_v5_version_1_e20/checkpoint_epoch_4.pth

# 正式训练 v5.5
uv run python train.py --debug false --config config_version_1.yaml \
  --save_dir weight_dir/models_v5_5_version_1_e40 \
  --model v5.5 --image_encoder retfound --gpu 0 --use_denoise false


# 内部测试
uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（内部测试）"


# 外部测试
uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（外部测试）"

uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（内部测试）"  
```

若尚未下好 RETFound 权重，可临时 `--retfound_pretrained false` 做结构调试（效果不会好）。
若 OOM：保持 `batch_size: 1`，或把 `model.top_k` 降到 16。

### 初版模型

> 按照医院的要求构造的模型，其处理逻辑如下：
> 对于一个样例，其输入为一个图像列表，以及对应的表格信息。
> 使用图像编码器对每个图像进行编码得到图像特征列表，
> 对于每个图像特征，与同一个表格信息处理得到的表格特征进行拼接，得到一个融合特征，并用这个融和特征进行最终分类，得到一个概率值。
> 按上述步骤对每个图像特征进行处理，你可能得到一个概率值列表，最终取他们的平均值作为最终的输出。
>
> 注意：
> 由于每个样例的图像列表数量不同，因此在进行数据集处理和 dataloader 构建的时候，你不能将多个样例拼接成为一个批> 次。对于单个模型，保持 `batch size = 1`。当然，如果开启了多 GPU 训练，则 `batch size` 的大小可以等于 GPU > 的数量
>
> ### v3 模型
>
> 由于单个样例中的图像列表中，存在一些图像和标签关系不大，或者是噪声容易影响模型误判，且初版模型中直接将所有图像> 特征拼接起来，没有进行有效的筛选。
>
> 因此 v3 模型中对此进行升级。对于一个样例的每个不同的图像，经过图像编码器后，再次设置一个模块去预测这个图像的重> 要性标签。然后选取 top_k 个图像特征，与对应的表格特征拼接，得到一个融合特征，并用这个融和特征进行最终分类，得> 到一个概率值。而不是每个图像特征都用于进行拼接计算，太过于耗显存。
>
> 当然拼接只是其中一个融合方法，你也可以设置使用交叉注意力机制进行融合，如果选择这个方式，则对应 v3.5 模型。



### v4 模型

在 v3 模型的基础上，进一步优化，例如使用注意力机制进行图像特征的筛选，而不是使用 top_k 个图像特征，仿照 DETR 类似的，使用 query 对图像特征进行查询，通过 query 与图像特征进行交叉注意力计算，得到最终用于与表格特征进行融合的图像特征，并用这个融和特征进行最终分类，得到一个概率值。

在此基础上进一步升级，该模型为 v4.5，在使用 query 与图像特征进行交叉注意力的计算的时候，将表格特征一并加进去，一起参与注意力计算，最终得到一个更好的融合特征用于做最后的分类。

**后续一般使用** `model_v4_5` **进行实验**

## pipeline 相关



### 图像预处理

除去常见的 resize 和 norm 外，还需要对图像进行降噪处理。

### 模型评估指标

最终训练完毕进行测试的时候，需要有常用的分类的指标，例如：

- 准确率（Accuracy）
- 精确率（Precision）
- 召回率（Recall）
- F1 值（F1 Score）
- 面积 Under 曲线（AUC）

其中准确率还要附带一个在最佳准确率下的最佳阈值

## 文件描述

- `processed*` 开头的 dataset 文件夹一般包含处理好后的数据集文件，在 `combined` 目录下以 `json` 格式存储。
- `raw_dataset` 表示原始数据集的位置
- `weight_dir` 表示训练好后的模型权重和 log 保存位置，其中 `README.md` 包含了模型的详细信息。
- `data_loader.py`, `data_loader_padding.py` 包含数据集读取逻辑（后者供 v5/v5.5 变长 batch + mask）
- `model.py` 包含了模型的定义
- `train.py` 包含了训练的逻辑
- `test_model.py` 包含了测试的逻辑
- `eda.py` 包含了数据集的探索性分析逻辑
- `config.yaml` / `config_version_*.yaml` 包含超参数与路径
- `models/` 含 RETFound 骨干与权重下载脚本



## 任务目标

存在三种标签 `ROP`，`是否治疗`, `是否复发`，实际上要求使用一个模型针对不同的标签，训练三个分类器出来。

默认的任务标签为 `ROP`，其他两个标签为 `是否治疗` 和 `是否复发`。后续带有 `version_2` 或者 `version_3` 的表示不同的任务标签

# 启动命令

注意，你训练用的数据集的路径需要再 yaml 文件中修改。

## 训练

```bash
uv run python train.py --debug false --config config_version_1.yaml --save_dir weight_dir/tmp/models_v4_5_version_1_e40 --model v4.5 --image_encoder resnet34 --gpu 3 --use_denoise false

uv run python train.py --debug false --config config_version_2.yaml --save_dir weight_dir/models_v4_5_version_2_e40 --model v4.5 --image_encoder resnet34 --gpu 3 --use_denoise false

uv run python train.py --debug false --config config_version_3.yaml --save_dir weight_dir/models_v4_5_version_3_e40 --model v4.5 --image_encoder resnet34 --gpu 3 --use_denoise false
```



## 测试
总共有 5 轮测试，附带绘图，如果不加绘图则去掉 auc_curve_name 即可

注意 test_model.py 里面选择测试验证集还是测试集，对应内部验证和外部验证

```bash
uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v4_5_rerun/best_model.pth \
  --model v4.5 \
  --image_encoder resnet34 \
  --gpu 0 \
  --use_denoise false \
  --auc_curve_name "有无ROP（外部测试）"

uv run python test_model.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v4_5_rerun/best_model.pth \
  --model v4.5 \
  --image_encoder resnet34 \
  --gpu 1 \
  --use_denoise false \
  --auc_curve_name "有无ROP（内部测试）"  


uv run python test_model.py \
  --config config_version_2.yaml \
  --model_path weight_dir/models_v4_5_version_2_e40/best_model.pth \
  --model v4.5 \
  --image_encoder resnet34 \
  --gpu 3 \
  --use_denoise false \
  --auc_curve_name "有无治疗（外部测试）"  


uv run python test_model.py --config config_version_3.yaml --model_path weight_dir/models_v4_5_version_3_e40/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 0 --use_denoise false --auc_curve_name "是否复发（内部测试）"
```



## 测试 sfy

> SFY 数据集（`processed_dataset_external_sfy/test_databalance.json`）的 34 维表格特征与训练集完全一致，可直接用于 v5/v5.5 外部验证；测试路径默认取配置里的 `test.test_data`。

```bash
# v5 模型（RETFound）
uv run python test_model.py \
  --config config_version_1_external_sfy.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（省妇幼外部测试-v5）"

uv run python test_model.py \
  --config config_version_2_external_sfy.yaml \
  --model_path weight_dir/models_v5_version_2_e40/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 1 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无治疗（省妇幼外部测试-v5）"

# v4.5 模型（ResNet）
uv run python test_model.py --config config_version_1_external_sfy.yaml --model_path weight_dir/models_v4_5_rerun/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 1 --use_denoise false --auc_curve_name "有无ROP（省妇幼外部测试）"

uv run python test_model.py --config config_version_2_external_sfy.yaml --model_path weight_dir/models_v4_5_version_2_e40/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 3 --use_denoise false --auc_curve_name "有无治疗（省妇幼外部测试）"

# 测试纯视觉模型
uv run python test_model_image.py --config config_version_1_external_sfy.yaml --model_path weight_dir/Image/models_image_v4_5_version_1_e30/best_model.pth --image_encoder resnet34 --gpu 1 --use_denoise false

uv run python test_model_image.py --config config_version_2_external_sfy.yaml --model_path weight_dir/Image/models_image_v4_5_version_2_e40/best_model.pth --image_encoder resnet34 --gpu 3 --use_denoise false

# 测试表格模型
uv run python test_model_table.py --config config_version_1_external_sfy.yaml --model_path weight_dir/Table/models_table_v4_5_version_1_e40/best_model.pth --image_encoder resnet34 --gpu 0 --use_denoise false

uv run python test_model_table.py --config config_version_2_external_sfy.yaml --model_path weight_dir/Table/models_table_v4_5_version_2_e40/best_model.pth --image_encoder resnet34 --gpu 3 --use_denoise false
```



## 可视化

主要是图像的 grad-cam 以及注意力机制的可视化。

### v4.5（ResNet）

```bash
uv run python model_visual.py --config config_version_1.yaml --model_path weight_dir/models_v4_5_rerun/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 0 --use_denoise false --batch_size 1 --method attention
```

```bash
uv run python model_visual.py --config config_version_1.yaml --model_path weight_dir/models_v4_5_rerun/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 0 --use_denoise false --batch_size 1 --method gradcam
```

### v5（Scorer Grad-CAM + RETFound Grad-CAM++ + Decoder Attn）

统一接口，默认一次输出 A/B/D；结果在 `output/visual/heatmap_v5/`。

```bash
# 全部方法（默认 --method all）
uv run python visual/heatmap_v5.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 --image_encoder retfound \
  --gpu 1 --use_denoise false --batch_size 1 \
  --split val --num_samples 3 --max_images 8 \
  --method all
### v5 doctor patch（`raw_dataset/ROP_visual`）

解析 `list.xlsx`（珠江/省妇幼/省医）并映射到训练用 34 维表格特征，对医生指定图像跑 A+B+D，输出到 `output/visual/heatmap_patch/`。

```bash
uv run python visual/heatmap_patch.py \
  --config config_version_1.yaml \
  --model_path weight_dir/models_v5_version_1_e20/best_model.pth \
  --model v5 --image_encoder retfound \
  --gpu 1 --method all
```



# 单独为 image 设置一套 pipeline

一般以 `train_image.py` 为例，后续添加了 `_image` 后缀。

## training

```bash
uv run python train_image.py --debug true --config config_version_1.yaml --save_dir weight_dir/Image/models_image_v4_5_version_1_e10 --model v4.5 --image_encoder resnet34 --gpu 2 --use_denoise false

uv run python train_image.py --debug false --config config_version_1.yaml --save_dir weight_dir/Image/models_image_v4_5_version_1_e40 --model v4.5 --image_encoder resnet34 --gpu 2 --use_denoise false

uv run python train_image.py --debug false --config config_version_2.yaml --save_dir weight_dir/Image/models_image_v4_5_version_2_e40 --model v4.5 --image_encoder resnet34 --gpu 1 --use_denoise false

uv run python train_image.py --debug false --config config_version_3.yaml --save_dir weight_dir/Image/models_image_v4_5_version_3_e40 --model v4.5 --image_encoder resnet34 --gpu 3 --use_denoise false
```

**如果是 v5 模型的 image 版本**

正式训练（40 epoch）
config_version_1_image_v5.yaml 里默认保存目录是 weight_dir/Image/models_image_v5_version_1_e40，lr: 0.0005，epochs: 40：

```bash
uv run python train_image.py \
  --debug false \
  --config config_version_1_image_v5.yaml \
  --save_dir weight_dir/Image/models_image_v5_version_1_e40 \
  --model v5 \
  --image_encoder retfound \
  --gpu 0 \
  --use_denoise false
```

断点续训（可选）

```bash
uv run python train_image.py \
  --debug false \
  --config config_version_1_image_v5.yaml \
  --save_dir weight_dir/Image/models_image_v5_version_1_e40 \
  --model v5 \
  --image_encoder retfound \
  --gpu 3 \
  --use_denoise false \
  --resume weight_dir/Image/models_image_v5_version_1_e40/checkpoint_epoch_4.pth
```


测试命令（README 也没写）
test_model_image.py 文件头里有 v5 测试示例，但 README 的 image test 部分同样只有 v4.5：

```bash 
uv run python test_model_image.py \
  --config config_version_1.yaml \
  --model_path weight_dir/Image/models_image_v5_version_1_e20/best_model.pth \
  --model v5 \
  --image_encoder retfound \
  --gpu 0 \
  --use_denoise false \
  --batch_size 1 \
  --auc_curve_name "有无ROP（外部测试-纯图像v5）"
```

注意：测试示例里的 model_path 是 e20，而你的 v5 image 配置默认训练到 e40，测试时路径
要和实际训练输出一致。



## test

```bash
uv run python test_model_image.py --config config_version_1.yaml --model_path weight_dir/Image/models_image_v4_5_version_1_e30/best_model.pth --image_encoder resnet34 --gpu 1 --use_denoise false

uv run python test_model_image.py --config config_version_2.yaml --model_path weight_dir/Image/models_image_v4_5_version_2_e40/best_model.pth --image_encoder resnet34 --gpu 0 --use_denoise false

uv run python test_model_image.py --config config_version_3.yaml --model_path weight_dir/Image/models_image_v4_5_version_3_e40/best_model.pth --image_encoder resnet34 --gpu 2 --use_denoise false
```



## external_zy

```bash
uv run python test_model_image.py --config config_version_1_external_zy.yaml --model_path weight_dir/Image/models_image_v4_5_version_1_e30/best_model.pth --image_encoder resnet34 --gpu 2 --use_denoise false
```



# 单独为 table 设计一套 pipeline

一般以 `train_table.py` 为例，后续添加了 `_table` 后缀。

## training

```bash
uv run python train_table.py --config config_version_1.yaml --save_dir weight_dir/Table/models_table_v4_5_version_1_e40 --model v4.5 --image_encoder resnet34 --gpu 2 --use_denoise false
```

```bash
uv run python train_table.py --config config_version_2.yaml --save_dir weight_dir/Table/models_table_v4_5_version_2_e40 --model v4.5 --image_encoder resnet34 --gpu 0 --use_denoise false
```

```bash
uv run python train_table.py --config config_version_3.yaml --save_dir weight_dir/Table/models_table_v4_5_version_3_e40 --model v4.5 --image_encoder resnet34 --gpu 2 --use_denoise false
```



## test

```bash
uv run python test_model_table.py --config config_version_1.yaml --model_path weight_dir/Table/models_table_v4_5_version_1_e40 --image_encoder resnet34 --gpu 0 --use_denoise false

uv run python test_model_table.py --config config_version_2.yaml --model_path weight_dir/Table/models_table_v4_5_version_2_e40 --image_encoder resnet34 --gpu 0 --use_denoise false

uv run python test_model_table.py --config config_version_3.yaml --model_path weight_dir/Table/models_table_v4_5_version_3_e40 --image_encoder resnet34 --gpu 0 --use_denoise false
```

