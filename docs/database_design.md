# 数据库需求分析：本项目需要存哪些数据

> 面向 PPT「数据库与结果可视化」（slide 40）与训练、标注、推理各环节的落地设计。
>
> **已落地**：`app/db/schema.sql`（15 表 + 6 视图）、`app/db/*Repo.*`（C++ 数据层）、
> `tools/check_schema.py`（结构自检）。本文保留「为什么这样设计」的推演过程。

---

## 1. 需求从哪里来

| 来源 | 原文要求 | 对数据库的含义 |
|---|---|---|
| slide 40 | 数据库与结果可视化；MySQL / SQLite；创建数据库、表；表 `user`：id、name、role、department | 必须有用户表；算法处理结果要落库 |
| slide 40 | 算法处理结果的统计数据可视化 | 必须有可聚合的数值字段与时间戳 |
| slide 29 | 「保存训练结果，**模型文件及其相关信息保存到数据库**」 | 训练任务、超参、指标、模型文件路径都要入库 |
| slide 18 | 自动打标、编辑、管理 | 图片与标注框必须是**可查询、可改状态**的记录，不能只躺在 txt 里 |
| slide 17 | 前端界面：统计信息 | 需要「总数/已标注/未标注/类别分布」这类聚合查询 |
| slide 25 | 二分类模型组合，便于扩展类别、切换模型 | 模型要独立登记，一个训练可派生多个格式 |
| slide 16 | MVVM，Model 层封装「数据库接口」 | 表结构要能一对一映射成 C++ DAO 类 |

---

## 2. 现状：数据现在散在哪些文件里

先盘清家底，才知道数据库该补什么。

| 数据 | 现在的载体 | 结构 | 问题 |
|---|---|---|---|
| 数据集与图片清单 | `dataset_for_labeling/manifest.csv`、`summary.txt` | CSV | 只能在 Excel 里看，Qt 里没法按状态筛选 |
| 重复图记录 | `duplicates.csv`（3014 条） | CSV | 同上 |
| 类别定义 | `data.yaml`（nc=2，fresh/rotten） | YAML | 顺序敏感，散落在多个 yaml 里，容易错位 |
| 标注框 | `labels/<name>.txt`（归一化 5 元组） | 文本 | 无法跨图统计「rotten 有多少个框」 |
| 伪标签置信度 | `conf/<name>.txt`（与 labels 行序对应） | 文本 | 行序耦合，一旦错位无人察觉 |
| 训练参数与指标 | `work/runs/<name>/result.json` | JSON | 每次训练一个文件，横向对比要手工翻 |
| 每 epoch 曲线 | `work/runs/<name>/results.csv` | CSV | 画 loss/mAP 曲线要临时解析 |
| 模型文件 | `best.pt`、`best.onnx`、`best_int8.onnx` | 二进制 | 谁对应哪次训练、哪个是当前部署版，只能靠文件名猜 |
| 量化对比报告 | `quant_report.json` | JSON | 体积/速度/精度对比只存在于文件里 |
| **推理结果** | C++ 内存里的 `struct Detection` | 无持久化 | **缺口最大**：跑完就没了，PPT 要求的「结果入库 + 可视化」无从谈起 |
| **上传者 / 标记者 / 工作量** | 无 | — | 文件名里没有作者信息，`manifest.csv` 也没有。「谁传的、谁标的、每人标了多少」现在完全答不出来 |

**结论**：除了推理结果，其它数据都已有文件载体。数据库不是去"替换"这些文件，而是给它们建一层**可检索、可关联、可统计**的索引；文件继续当权威数据源（图片、权重），数据库存它们的"身份证"和"体检报告"。

---

## 3. 一条数据该不该入库：三条判据

| 类别 | 判据 | 处理方式 | 典型对象 |
|---|---|---|---|
| A. 必须入库 | 需要按条件查询、跨表关联、聚合统计 | 完整字段入库 | 图片元信息、标注框、训练指标、检测结果、用户 |
| B. 只存路径 + 指纹 | 体积大、只需被找到、内容本身不需检索 | 存绝对/相对路径 + 大小 + 哈希 | 图片文件、`.pt`/`.onnx` 权重、日志文件 |
| C. 不入库 | 可随时由 A/B 重新生成 | 不建表 | 标注 txt（由 bbox 表导出）、`data.yaml`（由 dataset 表生成）、`manifest.csv` |

判断 B 的关键理由：6004 张图约 703.6 MB，模型 10.2 MB + 3.1 MB。一旦把这些塞进 SQLite BLOB，单库膨胀到 GB 级，Qt 端每次查询都要跨页读，得不偿失。

---

## 4. 表清单

按业务链路分 6 组，共 15 张表（含 3 张可选）+ 5 个统计视图。

### 4.1 基础与权限（2 张）

**`user`** — PPT 明确点名，不可省。
| 字段 | 类型 | 说明 |
|---|---|---|
| id | INTEGER PK | |
| username | TEXT UNIQUE | 登录名 |
| display_name | TEXT | 界面上显示的名字（对应 PPT 的 name） |
| password_hash | TEXT | 单机版可存 SHA-256；不做登录则留空 |
| role | TEXT | 六种：`admin` / `uploader`（上传者）/ `annotator`（标记者）/ `reviewer`（复核者）/ `trainer` / `viewer`（PPT 的 role） |
| department | TEXT | PPT 的 department |
| is_active | INTEGER | 软删除，避免外键悬空 |
| created_at / last_login_at | TEXT | ISO8601 |

**`app_setting`**（可选，但强烈建议）— 键值配置。
`key TEXT PK, value TEXT, updated_at`。存 Python 解释器路径、ORT 路径、默认数据集、默认模型、界面主题等。好处是把现在散在脚本参数和硬编码路径里的东西收口，换机器不用改代码。

### 4.2 数据集、上传与标注（5 张，核心）

**`import_batch`** — 一次导入 = 一行，回答「这批图谁传的、从哪来、删掉了多少重复」。
| 字段 | 说明 |
|---|---|
| id, dataset_id → dataset.id | |
| uploader_id → user.id | 上传者 |
| source_dir | 原始来源目录（如 `archive/dataset/Train`） |
| scanned_count / imported_count / dup_count | 9018 → 6004、重复 3014，正好是这个批次的三列 |
| mode | `copy` / `link` / `move` |
| started_at / finished_at | |
| note | 硬链接失败退回复制之类的情况 |

> 没有这张表，「6004 张里哪 3014 张被判重复」只能回头翻 `duplicates.csv`；有了批次，换一批新图时重复率是升是降能直接比。

**`dataset`** — 对应「支持多个数据集，分别放在不同文件夹」。
| 字段 | 说明 |
|---|---|
| id / name / description | |
| root_path | 数据集根目录（图片所在） |
| data_yaml_path | 生成的 data.yaml 路径 |
| nc | 类别数 |
| split_config | 如 `{"train":0.7,"val":0.15,"test":0.15}` |
| image_count / labeled_count | 冗余计数，避免统计界面每次 count(*) |
| status | `raw` / `labeling` / `ready` / `archived` |
| owner_id → user.id | 数据集归属人（上传者） |
| created_at / updated_at | |

**`dataset_class`** — 类别的唯一权威来源。
| 字段 | 说明 |
|---|---|
| id, dataset_id → dataset.id | |
| class_id | 0/1/2…，**对应 labels txt 里的整数** |
| name | `fresh` / `rotten` |
| color / description | 标注框配色、判据说明 |
| UNIQUE(dataset_id, class_id) | |

> 这张表是防「class id 错位」这个致命坑的根本手段。`data.yaml` 以后由这张表**生成**，而不是手写再对拍。项目文档里反复强调顺序不能改，落到数据库就是唯一约束 + 不允许改 class_id。

**`image`** — 6004 行，标注工具的主表。
| 字段 | 说明 |
|---|---|
| id, dataset_id → dataset.id | |
| file_path | 相对 `dataset.root_path`，避免换盘符失效 |
| file_name / width / height | 宽高必须存，否则归一化坐标无法还原到像素 |
| sha256 | 去重依据（项目就是按内容哈希去重的），建索引可防重复导入 |
| split | `train` / `val` / `test` / `none` |
| label_source | `none` / `manual` / `auto` |
| label_status | `pending` / `pseudo` / `reviewed` / `skipped` |
| box_count | 冗余计数，负样本为 0 |
| min_conf / mean_conf | 伪标签质量，直接对应 `needs_review.txt` 的筛选逻辑 |
| import_batch_id → import_batch.id | 哪一批传进来的 |
| uploader_id → user.id | 上传者（批次级之外的单张补传也记在这里） |
| labeler_id → user.id | 标记者：这张图的框是谁画的 |
| reviewer_id → user.id | 复核者：伪标签转人工确认时由谁审的 |
| label_seconds | 该图标注耗时，前端上报；推时间差不可靠（中途会切走） |
| updated_at | 排序与「最近编辑」 |

> 注意本项目 `.png` 可能是 JPEG 数据，宽高不能靠扩展名推断，导入时用 `QImageReader` 实测写入。

**`bbox`** — 标注框明细，约 1.2 万行。
| 字段 | 说明 |
|---|---|
| id, image_id → image.id | |
| class_id | 逻辑外键到 `dataset_class(dataset_id, class_id)` |
| x_center / y_center / w / h | **归一化 0~1 的 REAL**，与 YOLO 格式一致，作为唯一真值 |
| conf | 伪标签置信度；人工标注为 NULL |
| source | `manual` / `auto` |
| is_verified | 人工是否复核过 |
| created_by → user.id | 画这个框的人；自动打标记系统账号（`auto`）或留 NULL |
| created_at / updated_at | |

**坐标只存归一化值，不存像素**。理由：像素坐标会随分辨率变化产生第二套真值，一旦两者不同步，训练数据和界面显示就会打架。像素坐标由 `x_center × width` 实时换算即可。反之，若要支持「旋转」，需另加 `angle` 字段（当前 PPT 只要求矩形框，先不加）。

### 4.3 训练（2 张）

**`train_run`** — 一次训练 = 一行，字段基本是 `result.json` 的映射。
| 字段 | 说明 |
|---|---|
| id, name | 如 `final`、`seed50` |
| dataset_id → dataset.id | |
| base_model | `yolo11n.pt` |
| epochs / batch / imgsz / lr0 / patience / freeze / seed / device | 超参，界面表单直接读写 |
| status | `queued` / `running` / `done` / `failed` / `cancelled` |
| progress | 当前 epoch，供进度条 |
| started_at / finished_at / duration_s | |
| run_dir / log_path | 文件位置（B 类，只存路径） |
| mAP50 / mAP50_95 / precision / recall | 汇总指标 |
| per_class_json | 分类别 AP，对应「必须分类别报告」的要求 |
| pid / exit_code / error_msg | QProcess 生命周期与失败原因 |
| created_by → user.id | |

**`train_epoch`** — 曲线数据，画 loss/mAP 图必需。
`id, run_id, epoch, box_loss, cls_loss, dfl_loss, precision, recall, mAP50, mAP50_95, lr`。
数据源就是 ultralytics 的 `results.csv`，一次 150 epoch 的训练 150 行，三次训练也不到 500 行。有了它，训练结果可视化不需要回头解析 CSV。

> 为什么不把曲线塞进 `train_run.curves_json`：JSON 无法做「取第 30 到 60 epoch」这类查询，Qt 端还得多写一层解析。拆表后直接 `SELECT ... ORDER BY epoch`。

### 4.4 模型资产（2 张）

**`model`** — 统一登记所有权重。
| 字段 | 说明 |
|---|---|
| id, train_run_id → train_run.id | 允许 NULL（外部导入的预训练模型） |
| name / version | |
| format | `pt` / `onnx` / `onnx_int8` / `onnx_fp16` |
| file_path / size_bytes | B 类 |
| nc / class_names_json | 冗余快照，模型自带类别顺序，加载时可校验是否与数据集一致 |
| is_deployed | 当前推理默认用哪个（同一时刻只允许一个为 1） |
| created_at | |

**`quantize_record`** — 量化记录，字段直接对应 `quant_report.json` 和报告里的对比表。
`id, source_model_id, target_model_id, method(static/dynamic), quant_format(qdq/qoperator), opset, calib_count, calib_source, quant_seconds, fp32_size, int8_size, size_reduction_pct, fp32_ms, int8_ms, fps_fp32, fps_int8, speedup, accuracy_drop, created_at`。

> 这张表的附加值：报告里那张「10.2 MB → 3.1 MB，-69.9%，×1.46」的表，以后可以由界面自动生成，且多次量化的结果可以横向比较。

### 4.5 推理与结果（2 张）

**`infer_task`** — 一次推理任务（单图 / 批量 / 视频）。
`id, task_type(image/batch/video), model_id → model.id, source_path, status, started_at, finished_at, duration_ms, image_count, frame_count, total_objects, fresh_count, rotten_count, avg_conf, fps, preview_path, created_by`。

**`detection_result`** — 算法处理结果明细，PPT 要求「放入数据库」的对象。
| 字段 | 说明 |
|---|---|
| id, task_id → infer_task.id | |
| image_id → image.id（可空）或 image_path | 单图任务可能不在数据集里，故保留路径兜底 |
| class_id / class_name | class_name 冗余，防止数据集被删后结果变空白 |
| conf | |
| x1 / y1 / x2 / y2 | **原图像素坐标**（画框直接用，不用再换算） |
| track_id / frame_index | 视频分析才用，图像任务为 NULL |
| created_at | |

> 注意存像素坐标与 `bbox` 存归一化并不矛盾：`bbox` 是训练用的真值（必须与 YOLO 一致），`detection_result` 是展示用的快照（尺寸已定，不会回流训练）。两者语义不同，各按各的存。

### 4.6 统计信息与审计（1 张表 + 6 个视图）

**统计信息是「算出来的」，不是「录进去的」**——这一条决定它该不该建表。

| 做法 | 特点 | 用在哪 |
|---|---|---|
| 实时视图 VIEW | 零存储，与明细永远一致，改完框立刻反映 | 所有「当前状态」类统计 |
| 快照宽表 | 能记住历史、可画趋势，需按天写入 | 只有趋势曲线 |
| 冗余计数列 | 查询最快，写入点一多就不一致 | 仅 `image_count` / `box_count` 这类 |

**视图（不占存储，随查随算）**

| 视图 | 回答的问题 | 底层表 |
|---|---|---|
| `v_dataset_progress` | 每个数据集：总图数、已标注、待标注、进度 % | dataset, image |
| `v_class_distribution` | 每类多少框、多少张图含该类（fresh / rotten 的 8.7 倍失衡一目了然） | dataset_class, bbox |
| `v_labeler_workload` | 每个标记者：标了几图、几框、平均耗时、复核通过率 | image, bbox, user |
| `v_train_compare` | 多次训练的 mAP50 / mAP50-95 / 耗时横向对比 | train_run |
| `v_detect_summary` | 每次推理或每天：图数、目标数、fresh vs rotten、平均置信度 | infer_task, detection_result |
| `v_detect_class_summary` | 按类别拆分的检测量（画饼图/柱状图） | detection_result |

> 为什么不建 `stat` 表存这些数字：一旦落表就要维护一致性，删框时漏更新一处，界面上的数字就是错的，而且错得无声无息。4 万行规模下视图是毫秒级。

**`daily_stat`** — 唯一必须落表的统计。
| 字段 | 说明 |
|---|---|
| stat_date | PK，一天一行 |
| images_uploaded / images_labeled / boxes_created | 当天上传、标注、画框量 |
| infer_images / objects_detected / fresh_count / rotten_count | 当天检测结果 |
| train_run_count | 当天训练次数 |

> 存在理由很硬：明细只记「最后一次修改时间」，「昨天标了多少」过一天就查不出来了。趋势图必须有快照。

**`operation_log`**（P2）— `id, user_id, action, target_table, target_id, detail_json, created_at`。记录「删了 30 个框」「覆盖他人标注」「启动训练」这类操作。答辩被问「标注被改坏了怎么办」时，这张表就是答案。

---

## 5. 表间关系

```
user ─┬─< import_batch ─< image        （uploader_id：谁上传的）
      ├─< dataset ─┬─< dataset_class
      │            └─< image ─< bbox  （labeler_id / reviewer_id：谁标的、谁复核的）
      ├─< train_run ─┬─< train_epoch
      │              └─< model ─┬─< quantize_record
      │                          └─< infer_task ─< detection_result
      └─< operation_log               （谁在什么时候改了什么）
```

`image` 有四个指向 `user` 的外键：`uploader_id`、`labeler_id`、`reviewer_id`，以及 `bbox.created_by`。所有工作量统计都是沿这几条边聚合出来的。

- `bbox.class_id` 是逻辑外键，指向 `dataset_class(dataset_id, class_id)`，不是全局 id。
- `model.train_run_id` 可空：既支持「训练产出」，也支持「外部导入预训练权重」。
- 删除策略：`dataset` 用软删除（`status='archived'`），否则删一个数据集会连带清空历史训练与检测记录，报告里的实验结果就没了。

---

## 6. 数据量与选型

| 表 | 预估行数 | 依据 |
|---|---:|---|
| image | 6,004 | 实测去重后图片数 |
| bbox | ~12,000 | 按每图 2 个框估（多果蔬混拍图会更多） |
| train_epoch | ~500 | 3 次训练 × 150 epoch |
| detection_result | ~18,000 | 批量跑完 6004 张 × 约 3 个目标 |
| import_batch | < 20 | |
| daily_stat | < 400 | 按使用一年估 |
| 其余 | < 1,000 | |
| **合计** | **< 4 万行** | 库文件预计 **20~40 MB**（不含图片与权重） |

**选型结论：SQLite**。
1. 数据量小两个数量级，MySQL 的服务进程、账号、端口在这个规模毫无收益；
2. 单机桌面应用，Qt 自带 `QSqlDatabase` 的 QSQLITE 驱动，零额外部署，拷走 exe + db 就能交作业；
3. PPT 写的是「MySQL、Sqlite」，二选一即可。
若老师明确要求联网多人协作，再迁移到 MySQL，字段设计可原样复用（只需改自增与时间类型）。

---

## 7. 分期落地建议

| 优先级 | 表 | 理由 |
|---|---|---|
| **P0 必做** | user, dataset, dataset_class, image, bbox, train_run, model | 直接对应 slide 40 / 29 的评分点；`image` 上的 uploader/labeler 一并建好，后面统计才有源 |
| **P1 可视化** | train_epoch, quantize_record, infer_task, detection_result, 6 个视图 | slide 40「结果统计可视化」与 slide 17「统计信息」的数据来源 |
| **P2 加分** | import_batch, daily_stat, app_setting, operation_log | 上传批次追溯、趋势快照、配置收口、审计留痕 |

P0 的验收标准：能回答「这个数据集有几张图、标了多少、每类多少个框、这次训练用的什么超参、best 权重在哪」。

---

## 8. 需要你确认的 5 件事

1. **`user` 表要不要真的做登录？** PPT 只要求建表。若不做登录，可保留默认 `admin` 记录、界面不做密码框，省掉整套会话逻辑。
2. **上传者 / 标记者要不要能区分到人？** 这是「标记者工作量」这类统计的前提。单机作业如果只有你一个人，所有记录会归到同一个默认用户，`v_labeler_workload` 就退化成「总共标了多少」，展示价值有限。折中方案：不做密码登录，但在界面右上角提供**切换当前用户**的下拉框，工作量统计立刻成立。
3. **视频分析做不做？** 不做就不用 `track_id` / `frame_index`，`infer_task` 也能砍掉一半字段。
4. **推理结果全量入库还是只存汇总？** 全量（1.8 万行）便于画置信度直方图；只存汇总则库更小，但「点开某张图看历史检测结果」就做不了。建议全量，反正不到 5 万行。
5. **2 类与 4 类消融对比怎么建？** 建议建成**两个 dataset 记录**，而不是改同一份的 `dataset_class` —— 后者会污染已有标注。
