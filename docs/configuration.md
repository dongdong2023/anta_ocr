# 配置文件参数说明

主配置文件位于项目根目录：

```text
config.yaml
```

程序启动时读取该文件，并在启动健康检查中校验核心配置、模型文件和 UI 资源。修改配置后需要重启程序生效。

注意事项：

1. 字段名必须保持和当前源码一致，尤其是 `WCS_Server.post`、`DWS_Client.post`，不要改成 `port`。
2. 不要通过配置或代码改 WCS 协议。
3. 不要改 PLC 通讯相关逻辑。
4. 相对路径按项目根目录解析。

## 1. Camera

```yaml
Camera:
  camera_num: 5
  ocr_camera: left
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Camera.camera_num` | int | `5` | DWS 报文期望的相机数量。当前启动校验只支持 `3` 或 `5`。 |
| `Camera.ocr_camera` | string | `left` | 用于 OCR 推理的相机方向。程序会查找 `<image_path>/<ocr_camera>_*.jpg`。 |

方向支持：

| `camera_num` | 支持方向 |
| --- | --- |
| `3` | `left`、`back`、`top` |
| `5` | `left`、`right`、`front`、`back`、`top` |

关键行为：

1. DWS 报文中的 `cam_num` 如果和 `Camera.camera_num` 不一致，程序会记录相机数量不匹配。
2. 如果 OCR 相机方向的条码结果包含 `Barcode;noread`，程序直接输出 `boxModel=2`，不会进入模型推理。
3. UI 预览当前固定优先查找 `left_*.jpg`，和 `Camera.ocr_camera` 不是同一个配置。

## 2. Model

```yaml
Model:
  qr_cls:
    model_path: model_path/qr_cls.onnx
  seg:
    model_path: model_path/1_order_detct_m.onnx
    roi: [0, 0, 5440, 3648]
    pad: 0
    imgsz: 1280
    iou: 0.25
    conf: 0.25
  template_cls:
    model_path: model_path/order_cls.onnx
  doc_detection:
    model_path: model_path/3_doc_layout_detection.onnx
    imgsz: 640
    iou: 0.25
    conf: 0.5
  uvdoc:
    model_use: true
    model_path: model_path/4_uvdocnet.onnx
  angle_cls:
    model_path: model_path/angle_cls.onnx
  use_gpu: true
```

### 2.1 通用模型参数

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.use_gpu` | bool | `true` | ONNX 推理是否请求 GPU。为 `true` 时优先使用 `CUDAExecutionProvider`，不可用时日志会报错并可能回退 CPU。 |
| `model_path` | string | `model_path/qr_cls.onnx` | ONNX 模型路径。相对路径按项目根目录解析，启动时会检查文件是否存在。 |

### 2.2 QR 分类模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.qr_cls.model_path` | string | `model_path/qr_cls.onnx` | QR/Datacode A/B 分类模型。用于判断 `stampAB`。 |

触发条件：

OCR 相机条码结果匹配类似下面格式时进入 QR 流程：

```text
Datacode;A;...
Datacode;B;...
```

### 2.3 订单区域分割模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.seg.model_path` | string | `model_path/1_order_detct_m.onnx` | 订单区域检测模型。 |
| `Model.seg.roi` | list[int] | `[0, 0, 5440, 3648]` | 在 OCR 图片中截取用于订单检测的 ROI，格式为 `[x1, y1, x2, y2]`。 |
| `Model.seg.pad` | int | `0` | 检测框裁剪时向外扩展的像素数。 |
| `Model.seg.imgsz` | int | `1280` | 检测模型输入尺寸。越大可能更准但更慢。 |
| `Model.seg.iou` | float | `0.25` | NMS IoU 阈值，通常范围 `0.0` 到 `1.0`。 |
| `Model.seg.conf` | float | `0.25` | 检测置信度阈值，通常范围 `0.0` 到 `1.0`。 |

调参提示：

1. `roi` 必须在图片尺寸范围内。
2. `conf` 太高容易漏检，太低容易误检。
3. `iou` 影响重叠框合并。
4. `pad` 太大可能引入无关区域，太小可能裁掉文字边缘。

### 2.4 模板分类模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.template_cls.model_path` | string | `model_path/order_cls.onnx` | 对分割出的订单区域做模板分类。当前类别名为 `A`、`B`。 |

当前逻辑中，模板分类 `class_id > 0` 的订单区域会被跳过，不进入后续 OCR 字段解析。

### 2.5 文档布局检测模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.doc_detection.model_path` | string | `model_path/3_doc_layout_detection.onnx` | 对订单图中的字段区域做布局检测。 |
| `Model.doc_detection.imgsz` | int | `640` | 布局检测输入尺寸。 |
| `Model.doc_detection.iou` | float | `0.25` | 布局检测 NMS IoU 阈值。 |
| `Model.doc_detection.conf` | float | `0.5` | 布局检测置信度阈值。 |

当前字段类别：

```text
PO, qty, size, EAN, GS1, goodNo
```

布局检测结果会和 OCR 文本框按中心点位置匹配。

### 2.6 UVDoc 矫正模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.uvdoc.model_use` | bool | `true` | 是否启用文档形变矫正。 |
| `Model.uvdoc.model_path` | string | `model_path/4_uvdocnet.onnx` | UVDoc 矫正模型路径。 |

注意：

1. 开启后会增加模型耗时。
2. 如果 `model_use: true`，启动检查会要求 `model_path` 文件存在。
3. 关闭后可提升速度，但对弯曲或透视明显的订单图片可能影响识别。

### 2.7 角度分类模型

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `Model.angle_cls.model_path` | string | `model_path/angle_cls.onnx` | 判断订单图片角度并旋转。当前类别映射为 `0`、`180`、`270`、`90`。 |

### 2.8 PaddleOCR 子模型路径

OCR 检测和识别模型路径当前不在 `config.yaml` 中配置，而是在 `models/onnxocr/utils.py` 中使用默认值：

| 子模型 | 当前默认路径 |
| --- | --- |
| OCR 检测 | `model_path/ppocrv5/det/det.onnx` |
| OCR 识别 | `model_path/ppocrv5/rec/rec.onnx` |
| 字典 | `model_path/ppocrv5/ppocrv5_dict.txt` |

如果现场需要替换 PaddleOCR 子模型，需要确认源码或打包参数同步更新，不能只改 `config.yaml`。

## 3. WCS_Server

```yaml
WCS_Server:
  ip: 127.0.0.1
  post: 40000
  ocr_id: 2
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `WCS_Server.ip` | string | `127.0.0.1` | 主程序作为 WCS TCP 服务端时绑定的 IP。 |
| `WCS_Server.post` | int | `40000` | 主程序监听端口。字段名必须保持 `post`。 |
| `WCS_Server.ocr_id` | int/string | `2` | 设备编号。用于 UI 显示、结果 `devNo`、远端图片路径 `/ocr{ocr_id}/...`。 |

绑定 IP 说明：

1. `127.0.0.1` 仅允许本机连接。
2. 需要 WCS 从其他机器连接时，配置为本机业务网卡 IP，或按现场策略配置。

结果中的 `imgUrl` 由 `ocr_id` 和当前时间生成，格式类似：

```text
/ocr2/2026/06/08/10/1780893600000
```

## 4. DWS_Client

```yaml
DWS_Client:
  ip: 127.0.0.1
  post: 2002
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `DWS_Client.ip` | string | `127.0.0.1` | DWS TCP 服务端 IP，主程序会主动连接它。 |
| `DWS_Client.post` | int | `2002` | DWS TCP 服务端端口。字段名必须保持 `post`。 |

DWS 报文要求：

1. 使用 STX/ETX 包帧。
2. JSON 触发报文需包含 `image_path`、`cam_num` 和相机方向字段。
3. 非 JSON 报文会被主程序原样转发到 WCS，不进入 OCR。

示例字段：

```json
{
  "left": ["Barcode;1233213;3000;10;3500;700"],
  "right": ["Barcode;noread"],
  "top": ["Barcode;noread"],
  "back": ["Barcode;noread"],
  "front": ["Barcode;noread"],
  "image_path": "C:/path/to/image_dir",
  "cam_num": 5
}
```

## 5. FTP_Client

```yaml
FTP_Client:
  protocol: ftp
  ip: 127.0.0.1
  port: 2122
  username: user
  password: password
  passive_mode: true
  img_ratio: 0.5
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `FTP_Client.protocol` | string | `ftp` | 文件上传协议，只支持 `ftp` 或 `sftp`。 |
| `FTP_Client.ip` | string | `127.0.0.1` | FTP/SFTP 服务端 IP。 |
| `FTP_Client.port` | int | `2122` | FTP/SFTP 服务端端口。FTP 常用 `21`，SFTP 常用 `22`。 |
| `FTP_Client.username` | string | `user` | 登录用户名。 |
| `FTP_Client.password` | string | `password` | 登录密码。建议保留为字符串。 |
| `FTP_Client.passive_mode` | bool | `true` | FTP 被动模式开关。仅 FTP 客户端使用，SFTP 不使用。 |
| `FTP_Client.img_ratio` | number | `0.5` | 当前源码未引用该参数，修改它不会影响上传、预览或压缩。 |

上传行为：

1. 远端目录使用结果中的 `imgUrl` 去掉开头 `/` 后得到。
2. 程序会递归上传 `image_path` 目录下的文件。
3. 上传前会等待图片数量和文件大小稳定，最长约 1.5 秒。
4. 如果 `1.json` 写入了临时目录，上传阶段会额外上传该 JSON 到远端目录。

## 6. QR_image

```yaml
QR_image:
  y_min: 200
  y_max: 400
  x_min: 1200
  x_max: 2000
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `QR_image.y_min` | int | `200` | QR/Datacode 坐标点向上裁剪的像素偏移。 |
| `QR_image.y_max` | int | `400` | QR/Datacode 坐标点向下裁剪的像素偏移。 |
| `QR_image.x_min` | int | `1200` | QR/Datacode 坐标点向右裁剪的起始偏移。 |
| `QR_image.x_max` | int | `2000` | QR/Datacode 坐标点向右裁剪的结束偏移。 |

当前 QR 裁剪逻辑使用 Datacode 坐标中的最小 `x`、最小 `y` 作为参考点：

```text
y1 = y_min_point - QR_image.y_min
y2 = y_min_point + QR_image.y_max
x1 = x_min_point + QR_image.x_min
x2 = x_min_point + QR_image.x_max
```

程序会把裁剪边界限制在图片尺寸内。如果裁剪区域无效，会跳过该 QR 候选。

## 7. save_img

```yaml
save_img: false
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `save_img` | bool | `false` | 是否保存模型中间图和 OCR 可视化结果。 |

保存目录包括：

```text
images/A
images/B
images/seg
images/seg_det
images/cls
images/order
images/order_det
images/ocr_result
```

现场稳定运行建议保持 `false`。排查识别问题时可短期开启，排查结束后关闭，避免磁盘 IO 和空间占用影响性能。

## 8. order_size

```yaml
order_size: [200000, 500000]
```

| 参数 | 类型 | 示例 | 说明 |
| --- | --- | --- | --- |
| `order_size[0]` | int | `200000` | 订单检测框面积下限。 |
| `order_size[1]` | int | `500000` | 订单检测框面积上限。 |

当前逻辑会跳过面积小于等于下限或大于等于上限的订单框：

```text
crop_width * crop_height <= order_size[0] -> 跳过
crop_width * crop_height >= order_size[1] -> 跳过
```

如果订单区域被检测到了但没有进入 OCR，优先检查该范围是否过窄。

## 9. OCR_template

```yaml
OCR_template:
  THRESHOLD: 70
  scanMode_1:
    EAN:
      key: ['EAN']
      direction: left
      special_rules:
        pattern: '\d+'
        total_length: 12
    Purchase Order No:
      key: ['Purchase Order No', 'Production No']
      direction: below
    Qty Total:
      key: ['Qty', 'Qty. Total']
      direction: below
    Size:
      key: ['Cust.Size', 'Size']
      direction: below
  scanMode_2:
    Purchase Order No:
      key: ['Purchase Order No', 'Production No']
      direction: below
    Qty Total:
      key: ['Qty', 'Qty. Total']
      direction: below
```

当前主推理代码没有直接引用 `OCR_template` 配置块。它更像历史模板匹配或预留配置。调整该块通常不会改变当前 `AIModelProcessor` 的 OCR 结果。

如果后续版本重新接入模板匹配，可按下表理解：

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `OCR_template.THRESHOLD` | number | 模板匹配阈值或文本匹配阈值。当前主流程未使用。 |
| `scanMode_1`、`scanMode_2` | map | 不同扫描模板或箱型下的字段规则集合。当前主流程未使用。 |
| 字段名，如 `EAN`、`Purchase Order No` | map | 需要抽取的业务字段。 |
| `key` | list[string] | 字段标签候选文本。 |
| `direction` | string | 从标签向哪个方向找值，例如 `below`、`left`。 |
| `special_rules.pattern` | string | 正则规则，例如 `'\d+'` 表示数字。 |
| `special_rules.total_length` | int | 字段长度约束，例如 EAN 长度。 |

## 10. 结果字段和配置关系

| 输出字段 | 来源 |
| --- | --- |
| `devNo` | `WCS_Server.ocr_id` |
| `ocrUuid` | 当前毫秒时间戳 |
| `imgUrl` | `WCS_Server.ocr_id` 和当前时间 |
| `sendTime` | 当前时间 |
| `boxModel` | 模型流程判断结果 |
| `boxModel1` | QR/Datacode A/B 结果 |
| `boxModel2` | 条码直通或 noread 结果 |
| `boxModel3` | OCR 字段识别结果 |

## 11. 推荐调参流程

1. 备份 `config.yaml`。
2. 一次只改一个参数。
3. 重启程序。
4. 用固定样本和本地辅助脚本验证。
5. 查看 `logs/YYYYMMDD.log` 是否有异常。
6. 查看 `logs/timing_YYYYMMDD.log` 对比耗时。
7. 现场稳定后关闭 `save_img`。

## 12. 常见配置模板

### 12.1 临时切换 CPU

```yaml
Model:
  use_gpu: false
```

适用于 GPU 环境异常时先恢复业务流程。CPU 模式可能明显变慢。

### 12.2 关闭 UVDoc 加速

```yaml
Model:
  uvdoc:
    model_use: false
    model_path: model_path/4_uvdocnet.onnx
```

适用于图片形变不明显、但 UVDoc 耗时较高的场景。关闭前后需要对比识别准确率。

### 12.3 使用 SFTP 上传

```yaml
FTP_Client:
  protocol: sftp
  ip: 192.168.1.10
  port: 22
  username: user
  password: password
  passive_mode: true
```

`passive_mode` 对 SFTP 不生效，但保留字段不影响运行。

### 12.4 修改 OCR 相机方向

```yaml
Camera:
  camera_num: 5
  ocr_camera: top
```

同时确认 DWS 报文包含 `top` 字段，图片目录中存在：

```text
top_*.jpg
```

如果 UI 需要预览，当前仍需要目录中存在 `left_*.jpg`。
