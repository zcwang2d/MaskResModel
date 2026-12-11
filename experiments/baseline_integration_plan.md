# 近期强基线接入清单（revised_20261120）

> 目的：回应审稿人 R1/R2「基线过时、代表性不足」。原则：**只推理公开权重、不重训基线**；输出 fused 图统一走本项目修复后的 `metrics_fixed.py` 口径计算；任何权重跑不通或缺失的方法，一律记录在案，不得填造指标。

## 一、待补基线一览

| 方法 | 出处 | 官方仓库（已核实） | 类型 | 接入要点 | 风险/备注 |
|---|---|---|---|---|---|
| CDDFuse | CVPR 2023 | https://github.com/Zhaozixiang1228/MMIF-CDDFuse | Transformer+CNN 双分支 | 仓库自带测试入口；输入需按其预处理缩放；输出落盘后转本项目指标管道 | 模型较大，CPU 推理慢；注意其训练用 MSRS，测试集需换成 TNO/RoadScene |
| SeAFusion | Information Fusion 2022 | https://github.com/Linfeng-Tang/SeAFusion | 语义感知实时 CNN | 仓库提供预训练权重与测试脚本；实时性强，是轻量路线的直接对照 | 依赖其检测/分割辅助分支时，仅取融合输出 |
| PIAFusion | Information Fusion 2022 | https://github.com/Linfeng-Tang/PIAFusion | 光照感知渐进 CNN | 同上，注意低照度样本的输入归一化 | 与 SeAFusion 同作者族，结果可比性好 |
| PMGI | AAAI 2020 | https://github.com/HaoZhang1018/PMGI | 梯度-强度保持 CNN | 通用融合框架，IVIF 为其子任务；按其 IVIF 配置推理 | 老仓库，可能要求 PyTorch 1.x / Python 3.7，建议独立环境 |
| U2Fusion | TPAMI（统一无监督融合） | https://github.com/hanna-xu/U2Fusion | 无监督 CNN | RoadScene 数据集发布方，与本测试集同源，优先接入 | 老仓库，环境兼容性需单独验证 |
| LRRNet | IEEE TPAMI 2023 | https://github.com/hli1221/imagefusion-LRRNet | 低秩表示前馈网络 | 主打轻量，与本文轻量化主张直接对照；权重随仓库发布 | 代码基于 PyTorch ≥1.8，逐版本核对 |
| SDNet | Squeeze-and-Decomposition 融合网络 | **官方仓库待投稿前核对**（已确认被 VIF-Benchmark 集成，见下） | 挤压-分解 CNN | 先经 VIF-Benchmark 统一框架推理；论文题录需在正文参考文献中核对年份与出处 | 直链未经核实前，不在正文写仓库链接 |

## 二、可复用的统一基准框架

- **VIF-Benchmark**（Linfeng-Tang）：https://github.com/Linfeng-Tang/VIF-Benchmark
  已集成 PIAFusion、PMGI、RFN-Nest、SDNet、SeAFusion、U2Fusion 等，提供 `All_in_One.py` 统一推理入口。优先用它一次性产出多张基线 fused 图，再纳入本项目指标管道，减少逐仓库适配成本。
- **IVIF_ZOO**（RollingPlain）：https://github.com/RollingPlain/IVIF_ZOO ，综述配套资源索引，用于核对各方法题录与资源链接。

## 三、统一接入流程（每个基线一致）

1. 拉取官方仓库与公开预训练权重，放入独立目录（如 `baselines/<Method>/`），不与本项目代码混放。
2. 用同一测试清单推理：TNO 54 对、RoadScene 40 对；输入预处理与训练时保持一致，输出统一存为 `<pair_id>.png`。
3. 把 fused 图喂给修复后的指标管道（EN/SD/SF/AG/SSIM_VIS/SSIM_IR/MI/VIF/Q^AB/F/SCD），结果写入 `per_image/` 与汇总 JSON。
4. 显著性检验沿用 `significance_test.py` 框架（Wilcoxon 符号秩 + 二项符号检验），逐基线逐指标给出胜率与 p 值。
5. 在论文 Table 1 与定性图中只填**真实推理得到**的数值；跑不通的基线在回复信中说明原因，不用估算值占位。

## 四、环境与合规提示

- 老基线（PMGI、U2Fusion、SDNet）可能依赖 PyTorch 1.x / Python 3.7，**不要装进 papers08**；建议新建独立 conda 环境，用清华镜像安装依赖。
- 记录每个基线的：权重来源 commit、推理环境版本、输入分辨率、输出目录，保证可复现。
- 参考文献补全：上述方法若进入对比表，必须在正文与文献列表中补对应题录（作者、标题、期刊/会议、年份、DOI），逐条核验 DOI 有效性。

## 五、当前缺口（诚实记录）

- 本轮在本机（Windows + papers08，torch 2.11 CPU，无 TensorFlow）仅打通 **SeAFusion** 一个新基线，已完成两数据集推理与全指标闭环；其余方法数值尚未纳入 Table 1。
- TF1 系（PMGI、SDNet、U2Fusion、PIAFusion）在 VIF-Benchmark 内为 TensorFlow 1.x checkpoint；本机未安装且无法在 Windows + 现代 Python 上运行 TF1，需另备 Linux + TF1 环境后推理。
- CDDFuse、LRRNet 不在该 benchmark，需从各自原始仓库单独下载权重并做结构适配；本机当前缺 einops/timm，接入前需补依赖并验证算子兼容。

## 六、本机接入实测结果（20261120）

### 已打通：SeAFusion（PyTorch，Inf. Fusion 2022）

- 代码取自 VIF-Benchmark `SeAFusion/`（FusionNet.py / utils.py / datasets.py），权重 `Checkpoint/SeAFusion/SeAFusion.pth`（682,043 字节，API blob 校验与仓库 size 一致）。
- 本地适配入口：`baselines_code/run_seafusion.py`；指标补算：`scripts/extra_metrics_baseline.py --method SeAFusion`。
- 输出：`baselines/SeAFusion/{tno,roadscene_test}/fused/*.png`（54 + 40）、`metrics_extra.csv`、`summary.json`。

| 数据集 | EN | SD | SF | AG | SSIM_VIS | SSIM_IR | MI | VIF | Q^AB/F | SCD |
|---|---|---|---|---|---|---|---|---|---|---|
| TNO | 6.8432 | 36.5980 | 11.2500 | 31.7978 | 0.6314 | 0.6903 | 2.9759 | 0.9854 | 0.5514 | 1.7940 |
| RoadScene | 7.0754 | 42.4668 | 14.8426 | 42.6404 | 0.6236 | 0.6551 | 2.9912 | 1.0000 | 0.5385 | 1.8003 |

> 上表为真实推理结果，口径与主表 11 列一致（fused/IR/VIS 三方均 cv2 缩放到 256×256）。逐图 CSV 与配对检验见 `results/per_image/SeAFusion__*.csv`、`results/significance_summary.csv`。

### 配对显著性（Ours-full vs SeAFusion，Wilcoxon + 符号检验）

| 数据集 | 指标 | 胜/负/平 | 胜率 | p_sign | p_wilcoxon | 判定 |
|---|---|---|---|---|---|---|
| TNO | EN | 29/25/0 | 0.5370 | 0.6835 | 0.4208 | 持平 |
| TNO | SD | 21/33/0 | 0.3889 | 0.1337 | 0.0087 | 偏负（Wilcoxon 显著） |
| TNO | SF | 19/35/0 | 0.3519 | 0.0402 | 0.5905 | 混合/不稳健 |
| TNO | AG | 9/45/0 | 0.1667 | 0.0000 | 0.0000 | 显著落后 |
| TNO | SSIM_VIS | 44/10/0 | 0.8148 | 0.0000 | 0.0000 | 显著占优 |
| TNO | SSIM_IR | 4/50/0 | 0.0741 | 0.0000 | 0.0000 | 显著落后 |
| TNO | MI | 43/11/0 | 0.7963 | 0.0000 | 0.0000 | 显著占优 |
| TNO | VIF | 5/0/49 | 0.0926 | 0.0625 | 0.0431 | 基本持平 |
| TNO | QabF | 28/26/0 | 0.5185 | 0.8919 | 0.5757 | 持平 |
| TNO | SCD | 25/29/0 | 0.4630 | 0.6835 | 0.0843 | 持平偏负 |
| RS | EN | 20/20/0 | 0.5000 | 1.0000 | 0.3336 | 持平 |
| RS | SD | 17/23/0 | 0.4250 | 0.4296 | 0.6656 | 持平 |
| RS | SF | 19/21/0 | 0.4750 | 0.8746 | 0.7446 | 持平 |
| RS | AG | 4/36/0 | 0.1000 | 0.0000 | 0.0000 | 显著落后 |
| RS | SSIM_VIS | 22/18/0 | 0.5500 | 0.6358 | 0.4845 | 持平 |
| RS | SSIM_IR | 9/31/0 | 0.2250 | 0.0007 | 0.0002 | 显著落后 |
| RS | MI | 34/6/0 | 0.8500 | 0.0000 | 0.0000 | 显著占优 |
| RS | VIF | 0/5/35 | 0.0000 | 0.0625 | 0.0422 | 基本持平 |
| RS | QabF | 6/34/0 | 0.1500 | 0.0000 | 0.0000 | 显著落后 |
| RS | SCD | 14/26/0 | 0.3500 | 0.0807 | 0.0079 | 偏负（Wilcoxon 显著） |

**诚实结论**：相对 SeAFusion，Ours 在 MI（两数据集）、SSIM_VIS（TNO）上显著占优；在 AG 平均梯度（两数据集）、SSIM_IR 红外结构保留（两数据集）上显著落后；QabF/SCD 在 RoadScene 偏负；EN/SD/SF 多为持平。审稿回复中不得宣称对 SeAFusion 全面领先。

### 口径修正记录（20261120）

- 早期 `extra_metrics_baseline.py` 用 PIL BILINEAR 缩放，与主表/`per_image_significance.py` 的 cv2 缩放口径不一致，导致参考类指标（SSIM/MI/QabF/SCD）出现系统偏差；已统一为 cv2.resize(256,256)，两套逐图值复核零偏差。无参考指标 EN/SD/SF/AG 不受影响。

### 阻塞与待办

| 方法 | 状态 | 阻塞原因 / 下一步 |
|---|---|---|
| PMGI | 未跑通 | TF1 checkpoint；需 Linux + TF1 环境，本机不可行 |
| SDNet | 未跑通 | TF1 checkpoint；同上 |
| U2Fusion | 未跑通 | TF1 checkpoint；同上 |
| PIAFusion | 未跑通 | TF1 checkpoint；同上 |
| CDDFuse | 未接入 | 独立 torch 仓库；需下载权重、补 einops/timm、适配推理 |
| LRRNet | 未接入 | 独立 torch 仓库；同上 |
