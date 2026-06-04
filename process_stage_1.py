"""
处理医院的数据集，这里还没有进行下采样，主要是做 table 里面的示例与图像进行匹配，并生成 json 文件
"""

import re
import json
import pandas as pd
from pathlib import Path


def process_gdph():
    """处理GDPH医院的数据集"""
    # 定义路径
    base_dir = Path("raw_dataset/GDPH")
    csv_file = base_dir / "ROP_GDPH_woEmpty20251101.csv"
    image_dir = base_dir / "广东省人民医院ROP数据1101"
    output_dir = Path("processed_dataset/GDPH")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取CSV文件
    df = pd.read_csv(csv_file, encoding="utf-8")

    # 收集所有图像文件夹
    image_folders = {}
    for folder in image_dir.iterdir():
        if folder.is_dir():
            # 提取文件夹名称中的信息
            folder_name = folder.name
            # 匹配格式：姓名 住院号 检查时间
            match = re.match(r"(.+?)\s+([A-Z]?\d+)\s+(\d{8})", folder_name)
            if match:
                name = match.group(1).strip()
                id_num = match.group(2).strip()
                date = match.group(3).strip()
                # 使用住院号和日期作为键，因为可能有重名
                key = f"{id_num}_{date}"
                image_folders[key] = str(folder)

    # 按ID分组，收集每个ID的非空元数据
    id_metadata = {}
    for _, row in df.iterrows():
        # iD 设置为住院号
        id_num = str(row.get("住院号", "")).strip()
        if id_num:
            if id_num not in id_metadata:
                # 为每个 ID 号建立一个属性字典
                id_metadata[id_num] = {}
            # 收集非空的元数据
            for col in df.columns:
                if col not in ["住院号", "姓名", "检查时间"]:
                    value = str(row.get(col, "")).strip()

                    # ID 对应的属性字典里面只存储非空的值
                    if value and value not in ["nan", "NaN", ""]:
                        id_metadata[id_num][col] = value

    # 处理每一行数据
    results = []
    for _, row in df.iterrows():
        # 提取关键信息
        id_num = str(row.get("住院号", "")).strip()
        name = str(row.get("姓名", "")).strip()
        date = str(row.get("检查时间", "")).strip()

        # 处理日期格式，统一为YYYYMMDD
        if date:
            # 尝试解析日期
            try:
                date_obj = pd.to_datetime(date)
                date_str = date_obj.strftime("%Y%m%d")
            except:
                # 如果解析失败，尝试直接提取数字
                date_str = "".join(filter(str.isdigit, date))
        else:
            date_str = ""

        # 构建匹配键
        key = f"{id_num}_{date_str}"

        # 查找对应的图像文件夹
        image_path = image_folders.get(key, "")

        # 构建结果字典
        result = {"image_dir": image_path, "ID": id_num, "姓名": name, "检查时间": date}

        # 添加其他列的信息，并使用该ID的非空元数据填充
        for col in df.columns:
            if col not in ["住院号", "姓名", "检查时间"]:
                # 先获取当前行的值
                value = str(row.get(col, "")).strip()
                # 如果当前行的值为空，尝试使用该ID的非空元数据
                if not value or value in ["nan", "NaN", ""]:
                    if id_num in id_metadata and col in id_metadata[id_num]:
                        value = id_metadata[id_num][col]
                    else:
                        # 当前列是是否治疗，且不在 ID 字典中存在，则填充 0
                        if col == "是否治疗" or col == "是否复发":
                            value = "0.0"

                result[col] = value

        results.append(result)

    # 保存结果
    output_file = output_dir / "dataset.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"GDPH医院数据集处理完成，保存到 {output_file}")
    print(f"匹配到 {sum(1 for r in results if r['image_dir'])} 个图像文件夹")


def process_zjh():
    """处理ZJH医院的数据集
    注意，ZJH 里面的数据集由于读取的事 xlsx 文件，因此好像会对空值做填充，也就是说有无 ROP
    和有无治疗的列都不需要做特殊处理。
    """
    # 定义路径
    base_dir = Path("raw_dataset/ZJH")
    excel_file = base_dir / "ROP数据（ZJH）20251101.xlsx"
    image_dir = base_dir / "珠江医院ROP数据1101"
    output_dir = Path("processed_dataset/ZJH")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取Excel文件
    df = pd.read_excel(excel_file)

    # 收集所有图像文件夹
    image_folders = {}
    for folder in image_dir.iterdir():
        if folder.is_dir():
            # 提取文件夹名称中的ID号（开头的数字）
            folder_name = folder.name
            match = re.match(r"(\d+)", folder_name)
            if match:
                id_num = match.group(1).strip()
                image_folders[id_num] = str(folder)

    # 按ID分组，收集每个ID的非空元数据
    id_metadata = {}
    for _, row in df.iterrows():
        # 注意 ZJH 医院 xlsx 文件里面的 ID号前面有一个空格
        id_num = str(row.get(" ID号", "")).strip()
        # 去除小数点和后面的0，确保格式与文件夹ID一致
        if "." in id_num:
            id_num = id_num.split(".")[0]
        if id_num:
            if id_num not in id_metadata:
                id_metadata[id_num] = {}
            # 收集非空的元数据
            for col in df.columns:
                if col != " ID号":
                    value = str(row.get(col, "")).strip()
                    if value and value not in ["nan", "NaN", ""]:
                        id_metadata[id_num][col.strip()] = value

    # 处理每一行数据
    results = []
    for _, row in df.iterrows():
        # 提取关键信息（注意列名前面有空格）
        id_num = str(row.get(" ID号", "")).strip()
        # 去除小数点和后面的0，确保格式与文件夹ID一致
        if "." in id_num:
            id_num = id_num.split(".")[0]

        # 查找对应的图像文件夹
        image_path = image_folders.get(id_num, "")

        # 构建结果字典
        result = {"image_dir": image_path, "ID": id_num}

        # 添加其他列的信息，并使用该ID的非空元数据填充
        for col in df.columns:
            if col != " ID号":
                # 先获取当前行的值
                value = str(row.get(col, "")).strip()
                # 如果当前行的值为空，尝试使用该ID的非空元数据
                if not value or value in ["nan", "NaN", ""]:
                    if id_num in id_metadata and col in id_metadata[id_num]:
                        value = id_metadata[id_num][col.strip()]
                result[col.strip()] = value

        results.append(result)

    # 保存结果
    output_file = output_dir / "dataset.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"ZJH医院数据集处理完成，保存到 {output_file}")
    print(f"匹配到 {sum(1 for r in results if r['image_dir'])} 个图像文件夹")


def process_external_sfy():
    """处理SFY医院的数据集
    有无 ROP和有无治疗的列都不需要做特殊处理。
    """
    # 定义路径
    base_dir = Path("raw_dataset")
    excel_file = base_dir / "external_sfy.csv"
    image_dir = Path("/public/cjh/workspace/tmp/广东省妇幼保健院ROP数据（新）")
    output_dir = Path("processed_dataset_external_sfy")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取Excel文件
    df = pd.read_csv(excel_file)

    # 收集所有图像文件夹
    image_folders = {}
    for folder in image_dir.iterdir():
        if folder.is_dir():
            # 提取文件夹名称中的ID号（开头的数字）
            folder_name = folder.name.split()

            parent_idx, birth_time = folder_name[-2], folder_name[-1]

            image_folders[parent_idx + "_" + birth_time] = str(folder)

    # 按ID分组，收集每个ID的非空元数据
    id_metadata = {}
    for _, row in df.iterrows():
        # 注意 ZJH 医院 xlsx 文件里面的 ID号前面有一个空格
        parent_idx = str(row.get("住院号", "")).strip()
        birth_time = str(row.get("BIRTHDATE", "")).strip()

        if parent_idx and birth_time:
            key = parent_idx + "_" + birth_time

            # 匹配成功
            if key in image_folders:
                # 收集元数据
                for col in df.columns:
                    value = str(row.get(col, "")).strip()
                    if value and value not in ["nan", "NaN", ""]:
                        id_metadata[id_num][col.strip()] = value

    # 处理每一行数据
    results = []
    for _, row in df.iterrows():
        # 提取关键信息（注意列名前面有空格）
        id_num = str(row.get(" ID号", "")).strip()
        # 去除小数点和后面的0，确保格式与文件夹ID一致
        if "." in id_num:
            id_num = id_num.split(".")[0]

        # 查找对应的图像文件夹
        image_path = image_folders.get(id_num, "")

        # 构建结果字典
        result = {"image_dir": image_path, "ID": id_num}

        # 添加其他列的信息，并使用该ID的非空元数据填充
        for col in df.columns:
            if col != " ID号":
                # 先获取当前行的值
                value = str(row.get(col, "")).strip()
                # 如果当前行的值为空，尝试使用该ID的非空元数据
                if not value or value in ["nan", "NaN", ""]:
                    if id_num in id_metadata and col in id_metadata[id_num]:
                        value = id_metadata[id_num][col.strip()]
                result[col.strip()] = value

        results.append(result)

    # 保存结果
    output_file = output_dir / "dataset.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"ZJH医院数据集处理完成，保存到 {output_file}")
    print(f"匹配到 {sum(1 for r in results if r['image_dir'])} 个图像文件夹")


if __name__ == "__main__":
    print("开始处理数据集...")
    # process_gdph()
    # process_zjh()
    process_external_sfy()
    print("所有数据集处理完成！")
