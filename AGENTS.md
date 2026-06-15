# AGENTS.md

## 项目

工业 OCR 分拣桌面系统，运行于 Windows，使用 PyQt5 和 ONNXRuntime。

系统主要接收 DWS TCP 触发报文及图片目录，不直接负责相机采集。

主流程：

```text
DWS TCP 报文
-> 等待并读取指定目录图片
-> 选择 config.yaml 中 Camera.ocr_camera 对应的图片
-> 图像预处理/ONNX 分割、分类和 OCR
-> 后处理并生成 boxModel 结果
-> 发送结果至 WCS
-> 后台上传图片和 JSON 至 FTP/SFTP
```

## 严格禁止

- 禁止修改 WCS 协议格式、字段、帧结构和通讯语义。
- 禁止修改 PLC 通讯。
- 禁止大规模重构。
- 禁止删除已有日志或降低关键流程的日志可观测性。
- 禁止硬编码客户路径、模型路径、标定文件、IP 地址或认证信息。
- 禁止提交模型权重、生产日志、生产图片、客户数据或密码。
- 禁止直接修改 `build/`、`dist/`、`logs/`、`images/` 中的生成文件。

## 关键业务规则

- 稳定性优先，优先采用小范围、局部修复。
- DWS 使用 STX (`0x02`) 和 ETX (`0x03`) 包裹报文。
- DWS JSON 中的 `image_path` 指向本次触发的图片目录。
- OCR 相机方向由 `config.yaml` 中的 `Camera.ocr_camera` 决定。
- OCR 处理流程为 `image -> preprocess -> ONNX -> postprocess`。
- `boxModel=1`：二维码/Datacode 分类结果。
- `boxModel=2`：未形成有效 OCR 订单结果、图片缺失或模型处理异常时的回退结果。
- `boxModel=3`：成功形成订单 OCR 结果。
- WCS 发送失败会进入重试队列。
- 图片和结果 JSON 通过后台任务上传至 FTP/SFTP。

## Python 修改规则

- 保持现有模块边界和代码风格。
- 除非确有必要，不改变公开函数签名。
- 文件 IO、图片解码、模型推理和网络通讯必须保留错误处理。
- 修改相机方向、OCR、图片 IO 或通讯逻辑时，必须添加或保留清晰日志。
- 修改线程、队列、定时器、超时或重试逻辑时，必须说明时序和稳定性影响。
- 不得让耗时模型推理或文件上传阻塞网络接收线程和 UI 线程。
- 不得通过捕获异常后静默忽略故障；回退时应记录原因。

## 关键目录

- `main.py`：程序入口、消息队列、OCR 调度、WCS 发送和 FTP/SFTP 上传。
- `models/`：ONNX 模型封装、推理和 OCR 后处理。
- `utils/`：DWS/WCS 通讯、配置、日志、图片和 FTP/SFTP 工具。
- `ui/`、`ui_logic/`：PyQt5 界面和界面逻辑。
- `tests/`：自动化测试。
- `model_path/`：本地模型文件，不应提交新模型权重。
- `build/`、`dist/`：PyInstaller 生成目录，不直接编辑。
- `logs/`、`images/`：运行时生成数据，不作为源代码修改。

## 配置与运行环境

- 主要配置文件为 `config.yaml`。
- 运行前确认模型路径、相机数量、OCR 相机方向、WCS、DWS 和 FTP/SFTP 配置有效。
- GPU 推理由 `Model.use_gpu` 控制；修改推理提供程序时必须保留 CPU 回退或明确环境要求。
- 不在代码中覆盖现场配置值。

## 验证

代码修改后至少执行与改动相关的测试。完整基础验证命令：

```powershell
pytest -q
python main.py
```

涉及打包时再执行：

```powershell
pyinstaller main.spec
```

修改后需要报告：

1. 修改了哪些文件。
2. 每项修改的原因。
3. 执行了哪些命令以及结果。
4. 如何人工验证。
5. 尚存风险。

## 生产安全

- 生产问题优先局部修复，不进行顺手重构。
- 修改前确认不会影响 WCS、PLC、DWS 帧解析和现场通讯。
- 对图片未到齐、文件仍在写入、网络断开、队列拥塞和模型异常保留可恢复行为。
- 未经明确要求，不更改协议、业务判定含义或现场配置默认值。
