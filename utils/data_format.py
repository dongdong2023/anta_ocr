import json
import os
import numpy as np


def load_label_config(config_path):
    """从配置文件加载标签映射"""
    try:
        with open(config_path, 'r') as file:
            label_config = json.load(file)
        return label_config
    except json.JSONDecodeError:
        print(f"Error reading the label config file: {config_path}")
        return {}
    except Exception as e:
        print(f"Unexpected error loading label config: {e}")
        return {}


def json2txt(json_paths, label_config):
    """从 JSON 文件转换为 txt 文件"""
    # 获取所有的 JSON 文件
    json_files = [f for f in os.listdir(json_paths) if f.endswith('.json')]

    # 遍历并读取每个 JSON 文件
    for json_file in json_files:
        # 构建 JSON 文件的路径
        json_path = os.path.join(json_paths, json_file)

        try:
            # 读取 JSON 文件
            with open(json_path, 'r') as file:
                circle_data = json.load(file)
        except json.JSONDecodeError:
            print(f"Error reading JSON file: {json_path}")
            continue
        except Exception as e:
            print(f"Unexpected error with file {json_path}: {e}")
            continue

        # 列表保存每个结果行
        result_lines = []

        # 遍历 shapes 列表，寻找并修改形状为多边形近似圆
        for shape in circle_data.get("shapes", []):
            points = np.array(shape["points"])
            points[:, 0] /= circle_data["imageWidth"]  # normalize x
            points[:, 1] /= circle_data["imageHeight"]  # normalize y

            # 保留5位小数
            points = np.round(points, 5)
            points = np.clip(points, 0, 1)  # Ensure that values are <= 1

            # 获取标签索引，默认为 -1（如果没有标签对应的索引）
            class_index = label_config.get(shape['label'], 0)

            # Flatten points and convert to string with space separation
            points = points.flatten()
            result = " ".join(map(str, points))
            result = f"{class_index} {result}"

            # 将 result 加入到结果行列表
            result_lines.append(result)

        # 保存每个文件的结果到对应的 .txt 文件
        txt_file_path = os.path.splitext(json_path)[0] + ".txt"
        try:
            with open(txt_file_path, 'w') as txt_file:
                for line in result_lines:
                    txt_file.write(line + "\n")
        except Exception as e:
            print(f"Error saving to file {txt_file_path}: {e}")
            continue

    print("所有文件已更新为多边形格式并保存到文本文件！")



