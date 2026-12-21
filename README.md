# Vehicle Image Studio · 车型图工作室 2.1

制作一款车的两张目录图：**720 × 420 左向三分之四前侧**，以及 **267 × 120 朝右正侧视**。成品为透明 PNG。以两张原创机位示意图和可换的透明阴影模板做标定，不需要 Photoshop、PSD 解析器或其他专用技能。

| 主图机位 | 侧视机位 |
| --- | --- |
| ![主图机位示意](assets/main.png) | ![侧视机位示意](assets/side.png) |

上图是虚构几何参考，不是实车或样车定稿。仓库不附带品牌标识、车牌广告、实车照片或外部服务的访问凭据。

2.1 版会按轮胎落点控制阴影厚度及收尾，自动校平轻微歪斜的侧图，并交叉核对浅色车牌弱边。仍需标注接地点、轮框及牌面四角。更新版本后请从原始无阴影底图重新校准，不沿用上一版的审阅记录。

## 如何使用

将解压后的 `vehicle-image-studio` 文件夹放入本地技能目录，例如 `~/.codex/skills/vehicle-image-studio/`。若已经有同名版本，请先另存备份或在独立环境试用，不要合并两版目录。新会话可以说：

> 使用 $vehicle-image-studio 读取附带的车型清单，按标准制作主图和侧视透明 PNG；请复核年款、车款、颜色、双轮、车牌和阴影，无法确认的单独列出。

脚本负责清单解析、轮区变换、几何拟合、投影、阴影、透明度检查和交付复算。找资料、去背景、视角重建和视觉审阅需要执行任务的助手、相应图像工具或人工参与。**不能仅靠离线脚本从车名生成照片，也不自动识别真实车型或车色。** 不会自动上传素材。

## 安装与自测

在包含本文件的目录运行，使用 Python 3.10 或更新版本。已有环境可以跳过创建步骤。以下命令适用于 macOS / Linux：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/studio.py preflight
python -m unittest discover -s tests -v
```

Windows 可用 `py -m venv .venv`，不执行激活命令，把后面的 `python` 换成 `.venv\Scripts\python.exe`。请整批使用同一环境，升级图像库后应重新校准。测试使用临时目录及虚构素材，不改写用户文件。结构验收与目视验收互不替代。

## 试用入口

- 读取 [示例清单](examples/batch.csv)：`python scripts/jobs.py examples/batch.csv --out ../jobs.json`。预期一个任务、跳过一行。支持 UTF-8 CSV、XLSX 多表。必填车型/model、颜色/color；可选年款/year、配置/trim、是否作图/include。无作图列默认选中；有该列填是/否、yes/no、true/false 或 1/0。跳过明确否及重复项。出现冲突、公式或多色候选时查看 `issues`。退出码 0 正常、2 有待核实项、1 读写失败。输出文件必须是新文件。
- 运行完整样例：`python -m unittest discover -s tests -p test_studio.py -v`。包含双视图、替换素材、校验失败和重放测试，自动清理临时样本。手动演练可把 [单车配置](examples/pair.json) 和两张机位 PNG 复制到外部新目录，文件名分别用 `pair.json`、`front.png` 和 `profile.png`，按 [制作指南](references/production.md) 逐阶段运行。清单不等于单车配置。
- 更换素材：`python scripts/studio.py templates --out ../shadows` 导出两张基准阴影。按指南在本地任务目录配置自有的透明阴影、正视 Logo 或无边框完整正视牌面，无需修改仓库文件。

## 分享边界

只发布白名单内审核过的文件。请勿把使用过的整个安装目录直接压缩分享，避免夹带 .venv、缓存或临时文件。输入表、原图、自定义标识和复核记录存放在仓库外部。只使用获得授权的素材；需要在线图像工具时先确认资料可以发送。提交前仍要检查实际变更、历史和自定义素材。修改内置标定资源会触发完整性检查；日常定制请使用外部配置。
