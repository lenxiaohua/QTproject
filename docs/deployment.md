# 部署说明：单机版与 C/S 版

对应作业 day6 的两项：**单机部署**、**CS 部署**。

---

## 一、单机部署

### 一键打包

```bat
cmake -S app -B build -DCMAKE_PREFIX_PATH=E:/Qt/6.8.0/mingw_64 -DONNXRUNTIME_ROOT=E:/ort
cmake --build build -j 8
deploy\deploy_windows.bat build E:/Qt/6.8.0/mingw_64
```

脚本做四件事，每一步失败都有明确退出码：

| 步骤 | 内容 | 漏了会怎样 |
|---|---|---|
| 1 | `windeployqt` 补齐 Qt DLL 与 plugins | 双击提示缺少 Qt6Core.dll |
| 2 | 校验 `platforms\qwindows.dll` | 报 *no Qt platform plugin could be initialized* |
| 3 | 校验 `sqldrivers\qsqlite.dll` | 报 *QSqlDatabase: QSQLITE driver not loaded*，数据库页全空 |
| 4 | 拷 `onnxruntime.dll` + 模型 + config.ini | 推理页一开就崩，其余页面正常 |

`sqldrivers` 这一步特别容易漏：Qt 的 SQL 驱动是插件，`windeployqt` 在某些组合下
不会自动带 `qsqlite.dll`，而它缺失时程序不报错退出，只是所有数据库操作静默失败。

### 交付目录长什么样

```
交付目录/
  FruitFreshnessDetector.exe
  Qt6Core.dll / Qt6Gui.dll / Qt6Widgets.dll / Qt6Sql.dll / Qt6Charts.dll
  onnxruntime.dll
  platforms/qwindows.dll
  sqldrivers/qsqlite.dll
  config.ini
  models/best_int8.onnx
  work/qtproject.db          ← 想带数据就把它一起拷
```

`config.ini` 里的 `[paths]` 默认是相对**项目根**的路径。单独拷走这个目录时，
把 `database` 改成绝对路径，否则程序会在"可执行文件向上找 app/db/schema.sql"
失败后退回 exe 所在目录，库会新建在别处。

### 冒烟验证

```bat
FruitFreshnessDetector.exe --smoke-test
```

无鼠标操作的情况下依次切页并截图到 `app/docs/ui_*.png`，能出图说明
Qt 平台插件、Charts、SQL、ORT 四样都齐了。

---

## 二、C/S 部署

### 为什么不是"直接共享一个 .db"

SQLite 的写锁是文件级的。两个客户端同时点"保存标注"，第二个会等锁，
超时后抛 `database is locked`。所以 C/S 版把**数据库访问收口到一个服务端**，
客户端只发 HTTP，冲突由服务端串行化。

### 服务端

`tools/api_server.py`，只用标准库（`http.server` + `sqlite3`），不用 pip 装东西：

```bash
python tools/api_server.py --db work/qtproject.db --port 8765
python tools/api_server.py --selftest        # 自测：建临时库 → 跑一遍接口 → 退出

### 已验证的构建命令（本机实测）

```bash
cmake -S app -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=E:/Qt/6.12.0/mingw_64 \
      -DONNXRUNTIME_ROOT=E:/ort
cmake --build build -j 8
```

产物 `build/bin/FruitFreshnessDetector.exe`（约 1.4 MB）+ `onnxruntime.dll`
（构建脚本自动从 `ONNXRUNTIME_ROOT/lib` 拷到 exe 旁边）。

部署前用下面三条自查，任何一条失败都别急着打包：

```bash
./build/bin/FruitFreshnessDetector.exe --smoke-test   # 7 张截图，界面能建起来
./build/bin/FruitFreshnessDetector.exe --self-test    # 标注写 txt + 入库
./build/bin/FruitFreshnessDetector.exe --infer-test dataset_for_labeling/apple_fresh_0001.png
```

```

自测覆盖 health / datasets / images / 写框 / 读框 / 进度 / 伪标注口径 / 非法类别拒绝
八个点（共 10 条断言），全部通过才算服务端可用。
其中「伪标注口径」专门验证：`source=auto` 的框计入 `labeled_images`（可训练），
但不计入 `reviewed_images`（人工复核），否则标记者工作量统计会被自动流程灌水。

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 存活与库路径 |
| GET | `/api/datasets` | 数据集列表 |
| GET | `/api/datasets/<id>/progress` | 进度（读 `v_dataset_progress` 视图） |
| GET | `/api/datasets/<id>/classes` | 类别（class_id 与 txt 行首对齐） |
| GET | `/api/datasets/<id>/images?status=pending&limit=50` | 待标注队列 |
| GET | `/api/images/<id>/boxes` | 某图的框 |
| POST | `/api/images/<id>/boxes` | 整体替换该图的框（事务内删旧插新） |
| GET | `/api/tasks?limit=20` | 推理任务列表 |

`--token` 打开后，所有请求要带 `X-Auth-Token`。

### 客户端怎么接

现在 Qt 客户端是单机模式（直接 `QSqlDatabase`）。改成 C/S 只需要替换数据层，
界面一行不动——`AppContext` 就是为这件事留的接缝。最小改法：

```cpp
// 用 QNetworkAccessManager 取待标注队列
QNetworkRequest req(QUrl(serverBase + "/api/datasets/1/images?status=pending"));
req.setRawHeader("X-Auth-Token", token.toUtf8());
auto *reply = manager->get(req);
connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
    for (const auto &v : obj.value("images").toArray()) { /* 填列表 */ }
    reply->deleteLater();
});
```

保存标注则 POST 到 `/api/images/<id>/boxes`，body 为
`{"user_id":1,"boxes":[{"class_id":0,"x":0.500000,"y":0.480000,"w":0.220000,"h":0.190000}]}`
—— 坐标就是 YOLO 的归一化值，和 `bbox` 表、txt 完全一致，不需要来回换算。

### 换 MySQL

服务端只有一个 `connect()` 函数建连接，改三处即可：
`sqlite3.connect` → `pymysql.connect`；`?` 占位符 → `%s`；
`strftime(...)` 默认值改成 MySQL 的 `CURRENT_TIMESTAMP` 或由应用层写入。
`app/db/schema.sql` 里的视图语法基本相同，`AUTOINCREMENT` 要改成 `AUTO_INCREMENT`。

---

## 三、部署前检查清单

- [ ] `python tools/check_app.py` 无问题
- [ ] `python tools/check_schema.py` 表/视图/约束全过
- [ ] `python tools/api_server.py --selftest` 10 条断言全 OK
- [ ] `python tools/import_dataset.py` 已灌数据（`v_dataset_progress.total_images` 不为 0）
- [ ] `deploy_windows.bat` 退出码 0
- [ ] 双击 exe，首页有数字（不是"数据库未打开"）
- [ ] 推理页选 `models/best_int8.onnx`，跑 1 张图，结果统计页出现任务
