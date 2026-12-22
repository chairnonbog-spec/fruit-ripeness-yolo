# 水果成熟度数据集：采集与 labelImg 标注规范

> 适用范围：把本项目的合成演示数据（synthetic）替换为**手机/相机实拍数据**并重新训练。
> 合成数据仅用于跑通训练、评估与演示链路；真实课程项目/答辩演示建议使用本规范采集并标注的真实数据重新训练，报告中明确区分“合成数据链路验证指标”与“实拍数据指标”。

---

## 1. 类别定义（9 类，与 `data.yaml` 严格一致）

检测与成熟度分级**合并为单一 YOLO 检测任务**，每个目标框只属于一个类别：

| id | 类别名（data.yaml） | 中文含义 | 视觉判定要点（以果实表面占投影面积最大的状态为准） |
|---:|---|---|---|
| 0 | `apple_unripe` | 苹果·未熟 | 以青绿/黄绿色为主，果面硬挺，无明显红晕或褐变 |
| 1 | `apple_ripe` | 苹果·成熟 | 以品种成熟色为主（红/红黄），色泽饱满，无明显大面积褐斑/霉斑 |
| 2 | `apple_overripe` | 苹果·过熟 | 明显发暗、褐变、皱缩，或出现大面积黑斑、软烂、霉斑 |
| 3 | `banana_unripe` | 香蕉·未熟 | 以青绿色为主，果皮紧实，两端青绿，无明显黄化 |
| 4 | `banana_ripe` | 香蕉·成熟 | 以黄色为主，允许少量褐点/两端略青，但未大面积褐变 |
| 5 | `banana_overripe` | 香蕉·过熟 | 大面积褐变/发黑、密集黑斑（芝麻点成片）、明显软塌或霉变 |
| 6 | `orange_unripe` | 橙子·未熟 | 以青绿/黄绿色为主，果皮紧实 |
| 7 | `orange_ripe` | 橙子·成熟 | 以橙色/橙黄色为主，色泽鲜亮，无大面积褐斑/霉斑 |
| 8 | `orange_overripe` | 橙子·过熟 | 明显发暗/褐变、失水皱缩、软烂，或出现白色/灰绿色霉斑 |

**类别顺序不可随意改动**：模型输出索引、可视化配色、评估脚本和 Gradio 统计都按 `data.yaml` 的 `names` 解析。若只更换图片，不要改 `names`；若确实要增删类别，需同步修改 `data.yaml`、`src/classes.py` 与文档，并从头训练。

---

## 2. 实拍数据采集规范

| 项目 | 建议 |
|---|---|
| 数量 | 每类至少 100~150 个实例（9 类共约 900~1350 个框），图片 300~600 张；每类至少覆盖 30~50 张不同图片 |
| 设备 | 手机后置摄像头或普通相机；横屏/竖屏均可，保持全数据集方向一致（建议横屏 4:3 或 16:9） |
| 距离 | 单果占画面短边 20%~60%；同时采集单果特写、多果同框、稍远场景 |
| 角度 | 正面、侧面、俯视、斜 45° 各拍一些；不要只拍一个固定角度 |
| 光照 | 白天自然光、室内暖光、冷白光都要有；避免严重过曝/死黑；可包含轻微逆光与阴影 |
| 背景 | 桌面、木纹、桌布、厨房台面、纯色背景、超市货架等 4 种以上；避免全部同一背景 |
| 组合 | 每种水果 × 每个成熟度都要有；同一张图尽量包含 2~4 个不同水果/成熟度，贴近真实使用场景 |
| 遮挡 | 包含少量相互遮挡（遮挡面积 < 50%）；避免大量严重遮挡样本 |
| 负样本 | 可额外拍 20~30 张没有水果的桌面/背景图，放空 `.txt` 作为负样本；运行检查脚本时加 `--allow-empty` |
| 命名 | 用英文/数字/下划线，如 `apple_ripe_001.jpg`；不要用中文或空格，避免重复文件名 |
| 禁止 | 不要把合成图片混入实拍训练/验证集；不要用同一张图的不同裁剪同时进 train 和 val（数据泄漏） |

拍摄小技巧：每个场景先拍一张“全类合影”，再逐类补拍特写；拍完当天立即抽查 10 张，确认颜色/成熟度可分辨、无严重模糊再继续。

---

## 3. labelImg 安装与配置

### 3.1 安装

```bash
# 建议在单独环境或项目 venv 中安装（Linux 需要 Qt 依赖；Windows 直接 pip 即可）
pip install labelImg
labelImg
```

若 Linux 缺少 Qt 库，可先安装 `libqt5gui5 libqt5widgets5` 等系统包（Ubuntu: `sudo apt-get install pyqt5-dev-tools`），或使用 `pip install pyqt5 lxml` 后再运行 `labelImg`。

### 3.2 准备类别文件

在项目外（例如 `data_raw/` 目录）新建 `classes.txt`，**每行一个类别，顺序与 `data.yaml` 完全一致**：

```text
apple_unripe
apple_ripe
apple_overripe
banana_unripe
banana_ripe
banana_overripe
orange_unripe
orange_ripe
orange_overripe
```

### 3.3 打开与设置

1. 把待标注图片放进 `data_raw/images/`（先不要放 `.txt`）。
2. 启动 labelImg，点击 **Open Dir** 选择 `data_raw/images/`。
3. 点击 **Change Save Dir** 选择 `data_raw/labels/`（先手动建好该目录）。
4. 在左侧类别栏确认已加载 9 个类别；若没有，点击 **Open** 选择上面的 `classes.txt`（或 **Edit → Predefined classes** 选择）。
5. 把保存格式切换为 **YOLO**（左侧栏或菜单 **View → Auto Save mode** 旁的下拉框；PascalVOC 是 XML，YOLO 才是每图一个 `.txt`）。
6. 建议开启 **View → Auto Save mode**，每画完一个框自动保存；关闭 **View → Display Labels** 可减少遮挡。
7. 快捷键：`W` 创建矩形框，`A` 上一张，`D` 下一张，`Ctrl+S` 保存，`Ctrl+R` 调整默认保存目录，`Del` 删除选中框。画完框后在弹出列表中选择正确类别（不要用数字快捷键盲选，容易选错）。
8. 标注完成后关闭 labelImg，检查 `data_raw/labels/` 中每张图都有同名 `.txt`；`classes.txt` 不要留在 labels 目录（本项目检查脚本会忽略它，但建议移到 `data_raw/classes.txt`）。

### 3.4 标注目录约定

```text
data_raw/
├── classes.txt
├── images/
│   ├── apple_001.jpg
│   └── ...
└── labels/
    ├── apple_001.txt       # 每行: class_id cx cy w h（归一化到 0~1）
    └── ...
```

---

## 4. 框选规则（统一标准，减少标注噪声）

1. **紧贴外缘**：矩形框紧贴果实主体可见外轮廓，四周留 0~3 像素余量；不要框进大片背景，也不要切掉果肉。
2. **包含果柄，不包含叶片/枝条**：果柄与果实相连可一起框入；明显伸出的叶片、枝条、包装、标签不框入（若叶片与果实重叠且无法分开，以果实主体轮廓为准）。
3. **多果分别框**：同一张图里每个水果单独一个框，即使同类、相互接触也分别标注，不要合并成一个大框。
4. **相互遮挡**：
   - 遮挡面积 **< 50%**：正常标注，框住**可见部分**（或按未遮挡时的完整轮廓保持一致，推荐框可见部分）；
   - 遮挡面积 **≥ 70%** 或只露出很小一角：**不标注**，避免模型学习错误形状；
   - 前后两个水果重叠时，各自框自己的可见区域，不要把框画到前景水果上。
5. **画面边缘截断**：
   - 主体可见部分 **≥ 50%**：标注，框贴画面内可见轮廓（坐标不要超出 0~1）；
   - 只露出不到一半：不标注。
6. **小目标**：框的短边建议 ≥ 16 像素；太小的果实不标，避免 resize 后丢失。
7. **模糊/严重过曝/严重遮挡**：不标注或直接删除该图；同一图有清晰与模糊果实时，只标清晰目标。
8. **负样本**：没有目标的图保存为空 `.txt`；若大量负样本，检查脚本加 `--allow-empty`。
9. **一致性**：同一批数据由同一人按同一标准标注；相邻图片的同一种情况不要一会儿标一会儿不标。标注完成后按 `D` 键快速回看全部图片，再检查一遍类别和框。

---

## 5. 成熟度判定与边界情况

### 5.1 判定优先级

1. **先看颜色**：未熟=绿色系；成熟=该水果成熟特征色；过熟=发暗/褐变/黑斑。
2. **再看质地/缺陷**：出现明显皱缩、软塌、大面积黑斑/霉斑 → 过熟，即使仍有部分成熟色。
3. **最后看面积占比**：多种状态混合时，以果实**可见表面占投影面积最大**的状态为准。

### 5.2 常见边界情况处理

| 情况 | 处理规则 |
|---|---|
| 苹果青红各半（约 50/50） | 若红色已占主导且色泽饱满 → `apple_ripe`；若以青绿为主仅少量红晕 → `apple_unripe`；难以判断时按较低成熟度（未熟）并在备注记录，保持整批一致 |
| 香蕉黄中带少量青尖 | 仍为 `banana_ripe`；青绿面积超过一半 → `banana_unripe` |
| 香蕉出现少量芝麻褐点 | 仍为 `banana_ripe`；黑斑成片/大面积褐变 → `banana_overripe` |
| 橙子青黄各半 | 以绿色为主 → `orange_unripe`；以橙黄为主 → `orange_ripe` |
| 过熟 vs 腐烂/发霉 | 只要出现大面积褐变、皱缩、软烂或霉斑，统一归为 `*_overripe`（本任务不单列腐烂类）；局部小磕碰但主体成熟 → 仍按成熟度主体标注 |
| 青苹果 vs 未熟橙子 | 看**形状与果皮质感**：苹果有顶部凹陷/果柄/叶片、形状略方圆；橙子更圆、油胞细点、星状果蒂。颜色相近时不要只凭颜色判断 |
| 多个水果相互重叠 | 各自单独框；被遮挡 > 70% 的不标；不要把不同水果框进同一个框 |
| 同一张图有不同成熟度 | 每个框选各自类别，例如同时出现 `apple_unripe` 与 `apple_overripe` |
| 果面反光/阴影很重 | 以可见区域整体状态判断；无法判断成熟度则不要标 |
| 切开的/加工水果（果汁、果盘） | 本任务只识别完整水果，不标切开/加工品 |
| 塑料/玩具水果 | 不标（除非课程明确要求，且需单独说明） |

> 合成数据与实拍数据差异说明：合成数据用几何形状 + 颜色渐变 + 斑点/霉斑模拟成熟度，标签包含果柄/叶片；实拍数据请按本规范统一框果实主体。不要用合成数据指标直接推断实拍效果。

---

## 6. 标注检查、划分与统计

### 6.1 先检查再划分（或划分后检查）

```bash
# 原始数据放在 data_raw/{images,labels}，data.yaml 的 names 保持一致
python scripts/split_dataset.py --source data_raw --output dataset \
    --train 0.7 --val 0.2 --test 0.1 --seed 42
python scripts/check_labels.py --dataset dataset --data data.yaml --json-out reports/label_check.json
python scripts/dataset_stats.py --dataset dataset --data data.yaml --reports reports
```

> 注意：`split_dataset.py` 会清理并重写 `dataset/images/{train,val,test}` 与 `dataset/labels/...`，覆盖原来的合成数据划分。建议先把合成数据备份（或重新运行 `run_prepare_data.sh --force` 可重建），实拍数据划分前确认 `--source` 指向正确目录。

`check_labels.py` 会检查：

- **类别越界** `class_out_of_range`：`class_id < 0` 或 `>= nc`；以及 `bad_class`（非整数）
- **坐标越界** `coord_out_of_range`：`cx/cy/w/h` 超出 `[0,1]`，或框的 `x1/y1/x2/y2` 超出 `[0,1]`
- **空标注** `empty_label`：`.txt` 为空（默认报错；负样本可加 `--allow-empty` 降为警告）
- **重复框** `duplicate_box`：同一图中同类且 IoU ≥ 0.85（可用 `--duplicate-iou` 调整）
- **格式错误** `bad_format`：不是 5 列 / 坐标非数字 / NaN
- **退化框** `degenerate_box`：宽或高 ≤ 0
- **文件问题**：`missing_label`（图缺标注）、`orphan_label`（标注缺图）、`bad_image`（图片无法读取）

退出码：0=通过，1=有错误；报告写入 `reports/label_check.json`。所有 ERROR 修完后再训练。

### 6.2 划分要求

- 默认 7:2:1，按主类别分层，随机种子固定（默认 42），可复现。
- 每个类别在 train/val/test 中都应出现（脚本会保证每类至少 1 张进 val/test，若该类样本 ≥3）。
- 建议 val/test 各至少覆盖每类 10~20 个实例，评估指标才稳定。
- 同一场景/同一果实的连拍图不要跨 split 分布，否则指标虚高。

### 6.3 类别统计

`scripts/dataset_stats.py` 输出 `reports/dataset_stats.json`、`reports/dataset_class_distribution.png`、`reports/dataset_samples.jpg`。若某类实例数明显偏少（< 其他类 1/3），先补拍/补标，不要直接训练。

---

## 7. 替换为实拍数据后重新训练

1. 备份或移走合成数据：`mv dataset dataset_synthetic_backup`（不要提交到最终交付，除非明确说明）。
2. 按本规范准备 `data_raw/`，运行 `split_dataset.py` 生成新的 `dataset/`。
3. 检查 `data.yaml`：默认 9 类不变则无需修改；`synthetic` 字段改为 `false`（并在 README/报告中说明数据集为实拍）。
4. 运行 `bash run_train.sh`（默认从 `weights/pretrained/yolov8n.pt` 微调；实拍数据可适当增加 epochs 到 50~100，并保留早停）。
5. 运行 `bash run_eval.sh`，把新的真实指标写入 `reports/metrics.json`（会自动带 `dataset.synthetic=false`）。
6. 重新生成演示素材与截图：`python scripts/make_demo_assets.py`，更新演示视频/答辩材料。
7. 如实报告：**合成数据指标**与**实拍数据指标**分开列出，不能混用。

---

## 8. 标注质检清单（提交前逐项确认）

- [ ] 9 个类别都按 `data.yaml` 顺序使用，没有错选/漏选。
- [ ] 每张图都有同名 `.txt`，没有 `classes.txt` 混入 labels 目录。
- [ ] 所有框紧贴果实主体，无大片背景、无切掉果肉。
- [ ] 多果分别框；遮挡 > 70% 的未标；边缘截断按规则处理。
- [ ] 成熟度边界样本按第 5 节规则统一处理，并在备注中记录疑难样本。
- [ ] `check_labels.py` 0 ERROR 通过。
- [ ] `dataset_stats.py` 类别分布合理，可视化抽查 30 张无异常。
- [ ] train/val/test 无重复图片、无同一连拍跨集合泄漏。
- [ ] 真实数据与合成数据未混用；`data.yaml` 的 `synthetic` 标记正确。
