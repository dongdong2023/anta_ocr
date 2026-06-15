# 常见问题解决文档

本文面向工业 OCR 分拣系统的现场排查。当前项目主流程为：

```text
DWS 触发报文 -> 读取 image_path -> 选择 OCR 相机图片 -> preprocess -> onnx -> postprocess -> WCS 结果发送 -> FTP/SFTP 上传 -> UI 展示
```

排查时优先保证稳定性。不要改 WCS 协议，不要改 PLC 通讯相关逻辑。

## 1. 快速定位

### 1.1 常用启动和测试命令

在项目根目录执行：

```powershell
python main.py
```

项目说明中写的是：

```powershell
python test.py
```

但当前源码目录没有 `test.py`。如果现场版本补充了该文件，按项目说明执行；当前目录下已有 `tests` 单元测试，可用下面命令做基础回归：

```powershell
python -m unittest discover -s tests
```

本地联调辅助脚本：

```powershell
# 启动本地 FTP 测试服务
python test_ftp_server.py --host 127.0.0.1 --port 2122 --root ftp_root --username user --password password

# 模拟 DWS 服务端，等待主程序连接后发送触发报文
python send_dws_payload.py --listen --host 127.0.0.1 --port 2002 --image-path C:\path\to\image_dir --count 1

# 模拟 WCS 客户端，连接主程序并接收结果
python receive_wcs.py --host 127.0.0.1 --port 40000 --count 1
```

### 1.2 日志位置

默认日志目录：

```text
logs/
```

主要日志文件：

| 文件 | 用途 |
| --- | --- |
| `logs/YYYYMMDD.log` | 主程序、连接、上传、异常日志 |
| `logs/timing_YYYYMMDD.log` | 流程耗时、模型耗时、统计日志 |
| `logs/heartbeat_YYYYMMDD.log` | WCS 心跳日志 |

如果程序没有权限创建项目内 `logs` 目录，会回退到：

```text
%USERPROFILE%\ocr_nwe_ui_fast_p0fix_logs
```

### 1.3 UI 状态灯含义

| 状态 | 正常表现 | 常见异常 |
| --- | --- | --- |
| DWS | 绿色表示主程序已连接 DWS 服务端 | 红色表示 DWS 未连接或重连中 |
| WCS | 绿色表示已有 WCS 客户端连接到主程序 | 红色表示无 WCS 客户端 |
| FTP/SFTP | 绿色表示上传服务连接成功 | 红色表示连接失败或断开 |

## 2. 启动失败

### 2.1 启动校验失败

现象：

```text
启动校验失败
Missing config key: ...
Model file does not exist: ...
Required UI asset does not exist: ...
```

排查步骤：

1. 检查根目录 `config.yaml` 是否存在，YAML 缩进是否正确。
2. 检查 `config.yaml` 中必填项是否存在：`Camera`、`Model`、`WCS_Server`、`DWS_Client`、`FTP_Client`。
3. 检查模型路径是否存在。相对路径从项目根目录解析，例如 `model_path/qr_cls.onnx`。
4. 如果 `Model.uvdoc.model_use: true`，必须确保 `Model.uvdoc.model_path` 对应模型存在。
5. 检查 UI 资源：`ui/SICK-logo.png`、`ui/favicon.ico`。

### 2.2 程序提示已经运行

现象：

```text
程序已运行
检测到程序已经在运行，请勿重复启动。
```

原因：

主程序通过根目录 `app.lock` 防止重复启动。文件中记录了上一次运行的进程 ID。

排查步骤：

```powershell
Get-Content app.lock
Get-Process -Id <app.lock 中的 pid>
```

如果确认对应进程仍在运行，先关闭旧进程。只有在确认没有主程序进程占用时，才删除 `app.lock` 后重新启动。

### 2.3 WCS 端口占用

现象：

```text
Failed to bind to 127.0.0.1:40000
Port 40000 is already in use.
```

排查步骤：

```powershell
netstat -ano | findstr :40000
```

处理方式：

1. 关闭占用端口的旧程序。
2. 或在 `config.yaml` 中修改 `WCS_Server.post` 为现场可用端口。
3. 注意字段名必须保持 `post`，不要改成 `port`，代码当前按 `post` 读取。

## 3. DWS 触发异常

### 3.1 DWS 状态一直红色

原因可能是：

1. `DWS_Client.ip` 或 `DWS_Client.post` 配错。
2. DWS 服务端没有启动。
3. 防火墙阻断 TCP 连接。
4. DWS 服务端没有按 STX/ETX 帧发送。

排查步骤：

```powershell
Test-NetConnection <DWS_Client.ip> -Port <DWS_Client.post>
```

本地模拟 DWS：

```powershell
python send_dws_payload.py --listen --host 127.0.0.1 --port 2002 --image-path C:\path\to\image_dir --count 1
```

### 3.2 收到 DWS 但没有跑 OCR

常见原因：

1. DWS 报文不是 JSON。主程序会把非 JSON 帧原样转发给 WCS。
2. DWS 报文缺少 `image_path`、`cam_num` 或相机方向字段。
3. `cam_num` 与 `Camera.camera_num` 不一致。
4. `Camera.ocr_camera` 对应方向的条码结果包含 `Barcode;noread`。

关键行为：

如果 OCR 相机结果中出现 `Barcode;noread`，主程序直接输出 `boxModel=2`，不会进入模型推理。

### 3.3 相机数量不匹配

现象：

```text
Camera list length mismatch: actual=... expected=...
```

排查步骤：

1. 检查 DWS 报文中的 `cam_num`。
2. 检查 `config.yaml` 中 `Camera.camera_num`。
3. 3 相机模式支持 `left`、`back`、`top`。
4. 5 相机模式支持 `left`、`right`、`front`、`back`、`top`。

如果方向缺失，程序会把缺失方向填成 `Barcode;noread`，结果更容易走 `boxModel=2`。

## 4. 图片读取异常

### 4.1 日志提示 OCR image missing

现象：

```text
OCR image missing under <image_path>
```

主程序查找图片的规则：

```text
<image_path>/<Camera.ocr_camera>_*.jpg
```

例如 `Camera.ocr_camera: left` 时，会查找：

```text
left_*.jpg
```

排查步骤：

1. 检查 DWS 报文中的 `image_path` 是否是本机可访问目录。
2. 检查目录内是否存在 `{ocr_camera}_*.jpg`。
3. 检查图片是否还在写入中。主程序最多等待约 1 秒让 OCR 图片稳定。
4. 检查图片是否能被 OpenCV 解码，损坏文件会被判定为不可读。

### 4.2 UI 不显示预览图

当前 UI 预览查找的是 `left_*.jpg`，不是 `Camera.ocr_camera`。因此即使 OCR 相机配置为 `right` 或 `top`，UI 预览仍需要目录里有 `left_*.jpg`，否则主画面可能保持黑色。

日志可能出现：

```text
No preview image found under <image_path>
```

这不一定代表 OCR 没有执行，需要结合主日志中的 `[OCR] latency=... result=...` 判断。

### 4.3 结果 JSON 没写到图片目录

正常情况下，程序会写入：

```text
<image_path>/1.json
```

如果图片目录不可用或无权限，程序会写到临时目录：

```text
%TEMP%\ocr_nwe_ui_fast_p0fix_runtime\<ocrUuid>\1.json
```

之后 FTP/SFTP 上传阶段会尝试把该临时 JSON 上传到远端对应目录。

## 5. WCS 发送异常

### 5.1 WCS 状态一直红色

当前主程序是 WCS TCP 服务端，WCS 系统需要作为客户端连接到 `WCS_Server.ip:WCS_Server.post`。

排查步骤：

1. 检查 `WCS_Server.ip` 和 `WCS_Server.post`。
2. 如果需要被其他机器连接，`ip` 不要只填 `127.0.0.1`，可按现场网络配置绑定本机网卡 IP。
3. 检查防火墙是否放行端口。
4. 用 `receive_wcs.py` 模拟 WCS 客户端。

```powershell
python receive_wcs.py --host 127.0.0.1 --port 40000 --count 1
```

### 5.2 日志提示没有 WCS 客户端

现象：

```text
Skip sending WCS message because no active client connection is available.
```

处理方式：

1. 先让 WCS 客户端连接主程序。
2. 再发送 DWS 触发。
3. 如果发送失败，主程序会进入 WCS 重试队列，重试间隔从约 1 秒指数退避到最多约 10 秒。

## 6. FTP/SFTP 上传异常

### 6.1 启动时 FTP/SFTP 连接失败

现象：

```text
FTP/SFTP connection failed during startup
[FTP] connect failed: ...
[SFTP] connect failed: ...
```

排查步骤：

1. 检查 `FTP_Client.protocol`，只支持 `ftp` 或 `sftp`。
2. 检查 `FTP_Client.ip`、`FTP_Client.port`、`username`、`password`。
3. FTP 模式下检查 `passive_mode` 是否符合现场服务器要求。
4. 检查账号是否有创建目录和上传文件权限。

### 6.2 图片上传失败

现象：

```text
[FTP] upload failed
[SFTP] upload failed
local directory does not exist
local file not ready
```

排查步骤：

1. 检查 DWS 报文的 `image_path` 是否存在。
2. 检查该目录内图片是否写入完成。上传阶段最多等待约 1.5 秒让图片数量和大小稳定。
3. 检查远端目录是否允许创建。
4. 如果现场图片写入慢，先从 DWS 和相机侧确认图片落盘时序。

## 7. 模型和 GPU 异常

### 7.1 GPU 请求但 CUDA 不可用

现象：

```text
[ONNX] GPU requested but CUDAExecutionProvider is unavailable for ...
```

排查步骤：

```powershell
nvidia-smi
```

处理方式：

1. 检查 NVIDIA 驱动、CUDA、cuDNN、onnxruntime-gpu 运行环境。
2. 打包版本需确认 `_internal` 目录内 CUDA 相关 DLL 完整。
3. 需要先恢复稳定运行时，可临时设置：

```yaml
Model:
  use_gpu: false
```

CPU 模式一般更慢，需观察 `logs/timing_YYYYMMDD.log`。

### 7.2 OCR 结果不稳定或识别错误

优先检查：

1. `Camera.ocr_camera` 是否对应正确拍照方向。
2. `Model.seg.roi` 是否覆盖订单区域。
3. `Model.seg.conf`、`Model.seg.iou` 是否导致目标漏检或误检。
4. `order_size` 是否把正确订单框过滤掉。
5. `Model.uvdoc.model_use` 是否适合当前图片形变。开启会增加耗时，关闭可能影响矫正质量。
6. `save_img` 可短期开启查看中间图，但会增加磁盘 IO 和耗时，现场稳定运行建议关闭。

注意：当前主流程没有直接引用 `OCR_template` 配置块。它更像模板匹配预留或历史配置，调整它不会直接改变当前 `AIModelProcessor` 主推理逻辑。

## 8. 性能和积压

### 8.1 处理耗时过高

现象：

```text
[SLOW_MESSAGE] total latency ... exceeded 3.000s
```

排查步骤：

1. 查看 `logs/timing_YYYYMMDD.log` 中 `[FLOW_TIMING]`、`[MODEL_TIMING]`、`[OCR_MODEL_DETAIL]`。
2. 区分慢在 `ocr`、`wcs_send`、`json_write` 还是上传阶段。
3. 检查 GPU 状态字段：`gpu_util_pct`、`gpu_mem_mb`、`gpu_temp_c`。
4. 关闭 `save_img`，减少图片保存 IO。
5. 如 UVDoc 耗时过高，可评估 `Model.uvdoc.model_use: false` 对准确率的影响。

### 8.2 队列满或消息丢弃

现象：

```text
[QUEUE] message_queue is full
[QUEUE] sftp_queue is full
[QUEUE] dropping item
```

含义：

上游触发速度超过当前处理能力，程序等待一段时间后会丢弃队列项以保护整体稳定。

处理方式：

1. 降低 DWS 触发频率或确认是否重复触发。
2. 查看耗时日志定位瓶颈。
3. 检查 FTP/SFTP 是否长时间失败导致上传队列积压。
4. 检查 GPU 是否不可用导致模型退化到 CPU。

## 9. 结果类型判断

| `boxModel` | 含义 | 常见触发条件 |
| --- | --- | --- |
| `1` | QR/Datacode 识别到 A/B 印章类型 | OCR 相机结果包含 `Datacode;A` 或 `Datacode;B` 格式 |
| `2` | 条码直通或未进入有效 OCR | OCR 相机 `Barcode;noread`、图片缺失、模型异常、非目标箱型 |
| `3` | OCR 订单字段识别成功 | 分割到订单框，模板分类通过，OCR 和布局匹配得到字段 |

现场排查时先确认结果类型，再决定看条码输入、图片落盘、模型检测还是字段解析。

## 10. 变更配置的安全步骤

1. 修改前备份 `config.yaml`。
2. 一次只改一个参数。
3. 重启程序让配置生效。
4. 先用本地 DWS/WCS/FTP 脚本验证链路，再接入现场系统。
5. 对 WCS 协议、PLC 通讯保持不变。
6. 改完后检查 `logs/YYYYMMDD.log` 和 `logs/timing_YYYYMMDD.log`。
