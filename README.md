# 人脸真伪鉴别可视化展示系统

Face Anti-Spoofing Visualization System

一个轻量级 Flask Web 应用：上传人脸图像后，先通过 MTCNN 完成人脸阀门校验，
再调用本地训练的 ViT-B/16 鉴伪模型输出伪造概率，并按用户设定的阈值生成检测结论。
检测记录会写入 SQLite，可随时回看并导出 A4 PDF 报告。

> 鉴伪模型为本地训练的 ViT-B/16（FaceForensics++ 数据），其输出仅供课程设计、
> 软件著作权材料与界面演示参考，不可用于真实身份核验或安全决策。

> 完整的使用说明、接口约定与设计规范见
> [docs/系统使用说明与设计规范.md](docs/系统使用说明与设计规范.md)。

---

## 1. 功能一览

- 登录认证：Flask Session 登录，密码使用 Werkzeug 哈希存储。
- 人脸阀门：MTCNN 检测人脸，未检测到人脸直接拦截。
- 人脸裁剪：按最大人脸框裁剪并保存 224×224 人脸图，作为模型输入。
- 图像预处理：EXIF 方向校正、真实格式识别、最长边 500px 缩略图。
- 阈值检测：0.10–0.99 可调，伪造概率 ≥ 阈值时判定为“疑似伪造”。
- 数据持久化：SQLite 自动建库建表，记录用户、路径、尺寸、格式、概率、阈值、结论和时间。
- 历史档案：按检测时间倒序分页展示，仅能查看本人记录。
- PDF 报告：A4 版式，包含标题、缩略图、检测信息、概率条和红色大字结论。

## 2. 技术栈

| 层 | 技术 |
| --- | --- |
| 后端 | Python 3.10+ / Flask 3 |
| 前端 | HTML5 / CSS3 / 原生 JavaScript（无构建步骤） |
| 数据库 | SQLite（Python 内置 sqlite3） |
| 人脸检测 | mtcnn 1.0 + TensorFlow |
| 鉴伪模型 | PyTorch + timm（ViT-B/16 + 自适应注意力） |
| 图像处理 | Pillow / NumPy |
| PDF | ReportLab（内置中文 CID 字体） |

## 3. 目录结构

```text
.
├── app.py                       # Flask 入口、路由与 API
├── requirements.txt             # Python 依赖
├── database/
│   └── system.db                # 首次启动自动生成
├── modules/
│   ├── __init__.py
│   ├── db_manager.py            # 建表与增删改查
│   ├── face_preprocessor.py     # MTCNN 人脸校验、224x224 人脸裁剪与缩略图
│   ├── detector.py              # 鉴伪推理入口（加载模型、阈值判定）
│   ├── model.py                 # 本地 ViT 模型加载、图片预处理与 softmax
│   └── pdf_generator.py         # A4 PDF 报告
├── static/
│   ├── uploads/                 # 原图、人脸图与缩略图（运行时生成）
│   ├── css/style.css
│   └── js/main.js
└── templates/
    ├── login.html
    ├── index.html
    └── history.html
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

浏览器访问：<http://127.0.0.1:5000>

默认演示账号：

```text
用户名：admin
密码：123
```

首次启动会自动创建 `database/system.db` 并写入演示账号。
MTCNN 模型在第一次上传时延迟加载，第一次请求可能稍慢。
鉴伪模型（ViT-B/16，权重约 330 MB）在第一次检测时加载到 GPU，首次检测约需数秒。

> Windows 上 `tensorflow-cpu` 安装包较大（约 370 MB），请预留磁盘空间。
> 若所在网络安装困难，可先只安装其余依赖浏览界面；上传接口会返回
> “人脸检测组件未就绪”的 503 提示，不会影响登录与历史页面。

> 鉴伪模型依赖 PyTorch 与 timm。`pip install torch` 默认可能安装 CPU 版本，
> 请按本机 CUDA 版本安装对应的官方 wheel（例如 CUDA 12.1 的 `cu121` 索引）。
> 模型代码与权重默认取本仓库上一级目录（训练工程 PDI），也可用
> `FAS_MODEL_HOME` / `FAS_MODEL_WEIGHTS` 指定。

## 5. 页面与接口

### 页面

| 路径 | 说明 |
| --- | --- |
| `/login` | 登录页 |
| `/index` | 上传、阈值设置、检测与报告下载 |
| `/history` | 个人历史检测记录 |

### API

所有 JSON 接口统一返回：

```json
{ "code": 200, "msg": "success", "data": {} }
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/login` | 登录，body: `{"username":"admin","password":"123"}` |
| POST | `/api/logout` | 退出登录 |
| POST | `/api/upload` | multipart 上传，form 字段名 `file` |
| POST | `/api/detect` | body: `{"img_id":"...","threshold":0.6}` |
| GET | `/api/history?page=1&size=10` | 分页查询本人历史 |
| GET | `/api/export/<record_id>` | 下载 `detection_report_<id>.pdf` |

上传成功后返回 `img_id`、`thumb_url`、原图宽高、格式及人脸数量。
检测成功后返回 `record_id`、`label`、`is_fake`、`probability`、
`threshold_used`、`detect_time` 和 `img_info`。

## 6. 数据库设计

### users

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | INTEGER PK | 自增主键 |
| username | TEXT UNIQUE | 用户名 |
| password_hash | TEXT | Werkzeug 密码哈希 |
| created_at | TEXT | 创建时间 |

### detection_records

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | INTEGER PK | 记录编号 |
| user_id | INTEGER FK | 关联用户 |
| image_path | TEXT | 原图路径（项目相对路径） |
| thumb_path | TEXT | 缩略图路径 |
| width / height | INTEGER | 原图尺寸 |
| format | TEXT | JPEG / PNG |
| probability | REAL | 伪造概率 |
| threshold | REAL | 本次判定阈值 |
| result_label | TEXT | 真实 / 伪造 |
| created_at | TEXT | 检测时间 |

## 7. 配置项

通过环境变量覆盖默认配置：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FAS_SECRET_KEY` | 开发用固定值 | **生产环境必须改为随机长字符串** |
| `FAS_DB_PATH` | `database/system.db` | SQLite 文件路径 |
| `FAS_UPLOAD_DIR` | `static/uploads` | 上传目录 |
| `FAS_COOKIE_SECURE` | `0` | HTTPS 部署时设为 `1` |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | 监听地址 |
| `FLASK_DEBUG` | `0` | 本地调试时设为 `1` |
| `FAS_MODEL_HOME` | DeepFake 的上一级目录（PDI 工程根） | 模型代码与权重根目录 |
| `FAS_MODEL_WEIGHTS` | `results/Ama1_aps1_3/net_050.pth` | 权重路径（相对 `FAS_MODEL_HOME`） |
| `FAS_DEVICE` | 自动（优先 `cuda:0`） | 推理设备，如 `cuda:1`、`cpu` |

示例：

```powershell
$env:FAS_SECRET_KEY = "replace-with-a-long-random-secret"
$env:FAS_COOKIE_SECURE = "1"
python app.py
```

## 8. 实现说明

- **低耦合**：路由只负责参数校验与响应组装；数据库、人脸检测、模型调用、
  PDF 生成分别收敛在 `modules/` 下的独立模块。
- **人脸阀门**：调用 `check_and_process_image()`；MTCNN 未检测到人脸时抛出
  `NoFaceDetectedError`，接口层转换为 400 提示。
- **人脸裁剪**：上传阶段选取面积最大的人脸框，按中心外扩后裁成正方形，
  保存为 224×224 JPEG（`{img_id}_face.jpg`）。该尺寸与 FF++ 训练数据一致，
  检测时直接读取这张人脸图，不再使用整张原图。
- **鉴伪模型**：`detector.predict()` 延迟加载 `modules/model.py` 中的
  `DeepfakeEngine`（进程内单例），将人脸图按训练管线预处理（RGB、
  `mean=std=0.5` 归一化）后搬到 GPU。模型输出 2 类 logits，
  经 softmax 得到概率；训练标签约定 `0=伪造、1=真实`，因此 `probability`
  取第 0 类概率。满足 `probability >= threshold` 时判定为“疑似伪造”
  （默认阈值 0.5 等价于取概率更高的一类）。
- **模型配置**：网络结构复用训练工程的 `vit_adaptive_mattn_aps.py`，
  权重默认取 `results/Ama1_aps1_3/net_050.pth`；可通过 `FAS_MODEL_HOME`、
  `FAS_MODEL_WEIGHTS`、`FAS_DEVICE` 覆盖。模型缺失或 CUDA 初始化失败时
  检测接口返回 503。
- **图像安全**：客户端文件名不参与最终路径；文件使用 UUID 重命名，
  以 Pillow 真实识别格式，限制 10 MB，并对 `img_id` 做正则校验。
- **PDF 中文**：使用 ReportLab 的 `STSong-Light` CID 字体，无需额外安装中文字体。
- **报告隔离**：导出前按 `record_id + user_id` 查询，避免越权读取他人记录。

## 9. 常见问题

**Q：上传时提示“人脸检测组件未就绪”怎么办？**

确认已安装 `tensorflow-cpu`（Windows）或 `tensorflow`，并能执行：

```powershell
python -c "import tensorflow, mtcnn; print(tensorflow.__version__)"
```

安装后重启 Flask 服务。MTCNN 模型在第一次上传时加载，耐心等待数秒。

**Q：为什么第一次上传很慢？**

MTCNN 需要初始化检测网络并读取模型权重，属于一次性开销，后续请求会明显加快。

**Q：数据库在哪里？**

默认在 `database/system.db`；删除该文件并重启服务会重新建库（历史记录也会清空）。

**Q：模型权重放在哪里？如何切换权重？**

默认读取训练工程 `results/Ama1_aps1_3/net_050.pth`。可通过环境变量切换：

```powershell
$env:FAS_MODEL_HOME = "E:/Cross-domain_authentication_verification/PDI"
$env:FAS_MODEL_WEIGHTS = "results/Ama1_aps1_3/net_019.pth"
$env:FAS_DEVICE = "cuda:1"
python app.py
```

**Q：检测时提示“鉴伪模型未就绪”怎么办？**

确认当前 Python 环境已安装 `torch`、`timm`，且权重文件存在：

```powershell
python -c "import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.is_available())"
```

若使用 GPU，还需确认 torch 为对应 CUDA 版本的 wheel；也可临时设置
`FAS_DEVICE=cpu` 验证是否为 CUDA 环境问题。

**Q：模型输入是整张图还是人脸区域？**

上传阶段 MTCNN 会选取面积最大的人脸，按人脸框外扩裁剪并保存为
224×224 人脸图（`{img_id}_face.jpg`）；检测时直接把这张人脸图送入模型。
裁剪尺寸与 FF++ 训练数据一致，避免整图缩放导致的人脸占比过小问题。

## 10. 安全与合规提示

- 本项目默认口令与默认 `SECRET_KEY` 仅用于本地演示，上线前必须更换。
- 上传图片与检测结果属于敏感数据，实际部署应增加 HTTPS、访问审计、数据清理策略。
- 模型输出不构成身份真实性结论；请勿用于门禁、金融核验等真实场景。
