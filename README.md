# 人脸真伪鉴别可视化展示系统

Face Anti-Spoofing Visualization System

当前版本是精简后的本地功能骨架，只保留三条主链路：

1. **前端展示**：上传图像、展示检测结果、查看历史记录；
2. **后端模型接口**：MTCNN 人脸校验、224×224 人脸裁剪、本地 ViT 鉴伪推理；
3. **历史记录持久化**：检测结果写入 SQLite，分页查询历史记录。

当前版本不包含登录认证、用户体系和 PDF 导出，后续由前端、后端、历史记录三个模块分别扩展。

精简后的接口与设计说明见
[docs/系统使用说明与设计规范.md](docs/系统使用说明与设计规范.md)。

> 鉴伪模型为本地训练的 ViT-B/16，输出仅供课程设计、软件著作权材料与界面演示参考，
> 不可用于真实身份核验或安全决策。

---

## 1. 当前保留的能力

- 图像上传：支持 JPG / JPEG / PNG，最大 10 MB。
- 人脸阀门：MTCNN 检测人脸，未检测到人脸直接拦截。
- 人脸裁剪：选择面积最大的人脸，外扩 20% 后保存为 224×224 JPEG。
- 缩略图：最长边不超过 500 px，用于前端展示。
- 鉴伪模型：本地 PyTorch ViT 模型输出伪造概率，按阈值给出“疑似伪造 / 真实”。
- 历史记录：SQLite 自动建表，记录图像路径、尺寸、格式、概率、阈值、结论和时间。
- 前端页面：鉴别工作台 `/index` 与检测档案 `/history`，无需登录直接访问。

## 2. 技术栈

| 层 | 技术 |
| --- | --- |
| 后端 | Python 3.10+ / Flask 3 |
| 前端 | HTML5 / CSS3 / 原生 JavaScript（无构建步骤） |
| 数据库 | SQLite（Python 内置 sqlite3） |
| 人脸检测 | mtcnn 1.0 + TensorFlow |
| 鉴伪模型 | PyTorch + timm（ViT-B/16 + 自适应注意力） |
| 图像处理 | Pillow / NumPy |

## 3. 目录结构

```text
.
├── app.py                       # Flask 入口：页面、上传、检测、历史接口
├── requirements.txt             # Python 依赖
├── database/
│   └── system.db                # 首次启动自动生成
├── modules/
│   ├── __init__.py
│   ├── db_manager.py            # 检测记录建表与分页查询
│   ├── face_preprocessor.py     # MTCNN 人脸校验、224 人脸裁剪、缩略图
│   ├── detector.py              # 鉴伪推理入口与阈值判定
│   └── model.py                 # 本地 ViT 模型加载与 softmax
├── static/
│   ├── uploads/                 # 原图、人脸图与缩略图（运行时生成）
│   ├── css/style.css
│   └── js/main.js
└── templates/
    ├── index.html               # 鉴别工作台
    └── history.html             # 检测档案
```

## 4. 快速开始

建议使用 Python 3.10–3.12 的独立虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python app.py
```

浏览器访问：<http://127.0.0.1:5000/index>

首次启动会自动创建 `database/system.db`。
MTCNN 在第一次上传时延迟加载，鉴伪模型在第一次检测时延迟加载。

> 当前数据库结构已经移除用户表与 `user_id` 字段。
> 如果本地保留旧版本数据库，需先删除旧的 `database/system.db`，让应用重新建表。

> Windows 上 `tensorflow-cpu` 安装包较大（约 370 MB），请预留磁盘空间。
> 鉴伪模型依赖 PyTorch、timm 和本地权重文件，权重路径可通过环境变量配置。

## 5. API

所有 JSON 接口统一返回：

```json
{ "code": 200, "msg": "success", "data": {} }
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/upload` | multipart 上传，form 字段名 `file` |
| POST | `/api/detect` | body：`{"img_id":"...","threshold":0.6}` |
| GET | `/api/history?page=1&size=10` | 分页查询本机历史记录 |

当前没有登录接口、退出接口和 PDF 下载接口。
所有检测记录为本机共享数据，不做用户隔离。

## 6. 数据库设计

### detection_records

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | INTEGER PK | 记录编号 |
| image_path | TEXT | 原图路径（项目相对路径） |
| thumb_path | TEXT | 缩略图路径 |
| width / height | INTEGER | 原图尺寸 |
| format | TEXT | JPEG / PNG |
| probability | REAL | 伪造概率 |
| threshold | REAL | 本次判定阈值 |
| result_label | TEXT | 真实 / 疑似伪造 |
| created_at | TEXT | 检测时间 |

索引：`idx_records_time (created_at DESC, id DESC)`。

## 7. 配置项

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FAS_DB_PATH` | `database/system.db` | SQLite 文件路径 |
| `FAS_UPLOAD_DIR` | `static/uploads` | 上传文件目录 |
| `FAS_MODEL_HOME` | `DeepFake` 的上一级目录 | 模型代码与权重根目录 |
| `FAS_MODEL_WEIGHTS` | `results/Ama1_aps1_3/net_050.pth` | 权重路径（相对 `FAS_MODEL_HOME`） |
| `FAS_DEVICE` | 自动（优先 `cuda:0`） | 推理设备，如 `cuda:1`、`cpu` |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | 监听地址 |
| `FLASK_DEBUG` | `0` | 本地调试时设为 `1` |

示例：

```powershell
$env:FAS_MODEL_HOME = "E:/path/to/model-project"
$env:FAS_MODEL_WEIGHTS = "results/Ama1_aps1_1/net_050.pth"
$env:FAS_DEVICE = "cpu"
python app.py
```

## 8. 当前状态与边界

- 无登录认证与访问控制，仅适合本机演示。
- 无 PDF 导出、历史报告下载和文件下载接口。
- 历史记录不为用户隔离，所有记录共享同一张表。
- 模型接入链已预留，但当前权重文件与本地模型格式仍需后续模块确认。
- 前端、后端、历史记录三个部分可以分别继续开发，不需要恢复登录和 PDF 功能。

## 9. 模型调用链

```text
上传图片
  → MTCNN 检测人脸
  → 裁剪 224×224 人脸图
  → modules/detector.py:predict(face_path, threshold)
  → modules/model.py:DeepfakeEngine
  → 本地 ViT logits
  → softmax 伪造概率
  → 按阈值判定
  → 写入 detection_records
```

模型当前的实现位于 [modules/model.py](modules/model.py)，
推理入口位于 [modules/detector.py](modules/detector.py)，
上传校验与裁剪位于 [modules/face_preprocessor.py](modules/face_preprocessor.py)。

## 10. 安全与合规提示

- 本项目当前没有身份认证，不应直接暴露到公网。
- 上传图片与检测结果属于敏感数据，实际部署应增加访问控制、HTTPS、审计与清理策略。
- 模型输出不构成身份真实性结论；请勿用于门禁、金融核验等真实场景。
