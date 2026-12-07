<div align="center">

# CLAS

**约束引导的逻辑异常合成：指令编辑与 VLM 质量筛选**

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

</div>

---

**逻辑异常**不是划痕或凹坑。它违反的是关于物体的规则——零件数量不对、类别不对、
位置不对、排布关系不对。这类违规存在于**场景布局**中，而不在局部纹理里，因此无法
通过像素级扰动产生，也无法作为"缺陷"描述给文生图模型。

CLAS 把这个问题表述为**带约束的指令编辑**：从七类约束体系中抽取一条逻辑规则，写成
带负向约束的结构化提示词，交给指令跟随编辑模型作用在正常图上，由视觉语言模型在有限
重试下筛选，最后用 SAM 3 结合场景规则生成像素级掩码。

<div align="center">
  <img src="assets/framework.png" alt="CLAS 框架：(a) 逻辑异常合成 (b) 合成图像保真度评估 (c) 下游逻辑异常检测" width="100%">
</div>

**框架总览**（论文 Fig. 2）。**(a) 逻辑异常合成**：统一的正常/异常提示词送入 GPT-Image-2；
Qwen-VL-Max 依据异常与正常两套校验提示词审核每个候选图，未通过则在有限次数内重新生成；
合格图像经 SAM 3 分割加人工核验得到像素级掩码。**(b) 合成图像保真度评估**：LPIPS 衡量与真实
异常的感知相似度，FID 与 KID 衡量分布对齐程度。**(c) 下游逻辑异常检测**：合成图像分别用于
训练增强，以及作为补充的测试分布。

代码中的流水线与上图顺序一致：

```
正常图 ──▶ GPT-Image-2（五段式提示词）──▶ Qwen-VL-Max（v1..v5）
                                                │
                                  通过 ◀────────┴────────▶ 失败 ── 重新生成（K = 2）
                                    │
                                    ▼
                          SAM 3 + 场景规则 ──▶ 像素级掩码
```

## 代码结构

| 模块 | 作用 |
|---|---|
| `clas/prompts` | 七类约束体系、MVTec LOCO AD 与 VID-AD 提示词库、五段式提示词构造、消融用的负约束剥离器 |
| `clas/generation` | 数据集发现、编辑客户端、异常/正常图生成器（含有限重试） |
| `clas/quality` | Qwen-VL-Max 五维质检与重试策略 |
| `clas/masking` | SAM 3 后端、四种掩码策略（SRS / SDS / PUS / CIS）、变化提示、场景先验规则 |
| `clas/evaluation` | IoU/Dice、约束保真度（SSIM/PSNR/泄漏/局部性）、FID/KID/LPIPS、通过率、配对显著性检验 |
| `tools/` | 用例挑选、消融报告、提示词审计、掩码一致性 |

## 安装

```bash
git clone https://github.com/Stoveqin/CLAS.git
cd CLAS

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/check_env.py     # 检查哪些依赖可用
```

掩码构建还需要 **SAM 3** 及其权重：

```bash
git clone <官方 sam3 仓库> ../sam3
pip install -e ../sam3
mkdir -p checkpoints && cp /path/to/sam3.pt checkpoints/
```

## 密钥配置

接口密钥从环境变量读取。YAML 配置里不含密钥，只写要读的变量名（`api_key_env`）。

```bash
cp .env.example .env        # 然后填写
set -a && source .env && set +a
```

| 变量 | 用途 |
|---|---|
| `CLAS_EDIT_API_KEY` | 指令编辑模型（兼容 GPT-Image-2） |
| `CLAS_JUDGE_API_KEY` | 视觉语言质检模型（兼容 Qwen-VL-Max） |
| `CLAS_EDIT_BASE_URL` | 可选，覆盖接口地址 |
| `CLAS_JUDGE_BASE_URL` | 可选，覆盖接口地址 |

两个接口都是 OpenAI 风格的 `/chat/completions`，换成任何兼容服务都可以：
把 `base_url` 指过去、配好密钥即可。

## 快速开始

```bash
# 0. 只看会发什么提示词，不消耗额度
python -m clas gen --library mvtec_loco --dry-run --scenes breakfast_box

# 1. 查看提示词库与七类覆盖情况
python -m clas prompts --scene pushpins

# 2. 生成异常图（默认开启 VLM 质检 + 有限重试）
python -m clas gen --config configs/loco.yaml --library mvtec_loco \
    --normal-root ../data/MVTecLOCO --output-root outputs/loco/images

# 3. 用 SAM 3 构建像素级掩码
python -m clas mask --config configs/loco.yaml \
    --normal-root ../data/MVTecLOCO --mask-root outputs/loco/masks

# 4. 直接从记录统计通过率（不调用 API）
python -m clas report --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/screening.md

# 5. 约束保真度、局部性与掩码一致性
python -m clas eval --config configs/loco.yaml \
    --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/eval.json
```

也可以直接用脚本跑完整流程：

```bash
bash scripts/run_loco.sh
bash scripts/run_vidad.sh
```

## 生成结果

MVTec LOCO AD 的五个类别中，被违反的规则各不相同，而生成器的行为是一致的：早餐盒是
分格内容组成，果汁瓶是标签位置、液位与颜色，接线夹具是电缆数量、颜色与左右对称，图钉
与零件袋则是零件数量与类型。

<div align="center">
  <img src="assets/anomalies.png" alt="MVTec LOCO AD 五个类别的生成异常图" width="100%">
</div>

*图 7 — MVTec LOCO AD 五个类别的生成异常图。* 在 VID-AD 上，同一套提示词模板在十个
场景与另外四种拍摄变体上依然有效，其中若干涉及低光照、模糊或杂乱拍摄。

## 七类约束

每个异常类型只映射到一个约束族，这个映射是提示词设计、掩码构建与评估之间的接口：

| 类别 | 离散/连续 | 例子 |
|---|---|---|
| **Quantity** 数量 | 离散 | 少了一颗杏仁、多了一个图钉 |
| **Placement** 位置 | 连续 | 标签贴到了错误区域 |
| **Category** 类别 | 离散 | 油桃被换成了橙子 |
| **Order** 顺序 | 离散 | 左右两格内容物对调 |
| **Relation** 关系 | 离散 | 电缆与端子不再匹配 |
| **Length** 长度 | 连续 | 螺丝明显过短 |
| **Color** 颜色 | 连续 | 液体变成蓝色 |

`Mixed` 表示同时违反两条约束的复合违规（VID-AD 的 `Mix` 类型）。

与结构异常生成方法的根本差别在于**控制的形式**。MIRAGE 从自由文本提示词生成，覆盖
面广但几乎无法对连续属性做数值控制；GAA 以异常区域为条件做扩散，落点精确，但需要
把该区域作为输入；ComGEN 以部件结构为条件，部件级逻辑严谨，代价是依赖可靠的分割。
CLAS 不需要人工标注的异常掩码，也不需要预定义部件清单。

```python
from clas.taxonomy import default_taxonomy

taxonomy = default_taxonomy()
taxonomy.of("LOCO", "breakfast_box", "almonds_missing")   # 'Quantity'
taxonomy.of("LOCO", "breakfast_box", "杏仁缺失")            # 'Quantity'
```

## 五段式提示词

```python
from clas.prompts import StructuredPrompt

prompt = StructuredPrompt(
    instruction="Remove",
    target="the mixed area in the lower part of the right compartment",
    change="all almonds",
    negative=["do not add oatmeal or any other ingredient",
              "keep the fruit and the upper cereal unchanged"],
).render()
```

第 4 段（负向约束）是编辑不越界的关键，也正是论文主消融要去掉的因素。因为要对自由
文本做这个操作，剥离器采用规则实现，并且**可审计**——每条被删的子句都会记录下来：

```python
from clas.prompts.negative import strip_negative

strip_negative(
    "Remove only the almonds from the right compartment; "
    "do not add oatmeal; keep the fruit unchanged."
).stripped
# 'Remove only the almonds from the right compartment'
```

`tools/audit_prompts.py` 会报出任何"去掉负约束后与完整臂相同"的提示词。

## 像素级掩码

四种策略，按异常类型在
[`clas/masking/data/strategy_map.json`](clas/masking/data/strategy_map.json) 中指定：

| 策略 | 规则 | 适用 |
|---|---|---|
| **SDS** | `Clean(Φ_norm ⊕ Φ_gen)` | 数量、颜色、液位——差值本身就是异常 |
| **PUS** | `Φ_norm ∪ Φ_gen` | 位移类——原位置与目标位置都要标 |
| **CIS** | 保留 `overlap(S, H) > δ` 的实例 | VID-AD 低光照/模糊/网格背景，单靠分割不可靠 |
| **SRS** | 场景特定结构先验 | 图钉网格、零件袋"整袋减零件"、早餐盒分格、接线夹具 |

代码里还有 `OBJ`，它不是第五种方法，而是分割并集的退化情形——
`Clean(Φ_norm)`，不做差分也不做实例筛选。把它单列成一项，是为了让"这个异常在
编辑后的图里没有可分割区域"成为一个**被记录的决策**，而不是藏在兜底分支里。

两个内置库的实际分布：

| 数据集 | SDS | PUS | CIS | SRS | OBJ |
|---|---|---|---|---|---|
| MVTec LOCO AD（51 类） | 5 | 8 | 0 | 25 | 13 |
| VID-AD（30 类） | 0 | 0 | 29 | 1 | 0 |

`Φ(I, T)` 是对多个提示词、多个 SAM 3 实例取并集；`Clean(·)` 是形态学开运算加最小
面积过滤。

由于掩码与异常来自同一份提示词，它可以对准指定的约束类型，而不只是把"碰巧变了的地方"
标出来：

<div align="center">
  <img src="assets/fig6_anomalies_and_masks.png" alt="各约束类型下的生成异常图与像素级掩码" width="100%">
</div>

*图 6 — 生成异常图与对应的像素级掩码。* 上半部分为 MVTec LOCO AD 五个类别，下半部分为
VID-AD 在四种拍摄条件（模糊、低光照、线缆背景、网格背景）下的场景。VID-AD 原始发布只
提供图像级异常标签、没有像素级掩码，本方法在不改变原始图像与场景的前提下补上了这部分。

```python
from clas.masking import MaskBuilder
from clas.config import load_config

builder = MaskBuilder(load_config("configs/loco.yaml"))
records = builder.build_from_metadata("outputs/loco/images/breakfast_box/metadata.jsonl")
print(records[0].strategy, records[0].area, records[0].covered)
```

## 评估

```bash
# 与独立标注的参考掩码比对
python tools/mask_agreement.py \
    --manifest outputs/loco/masks/masks.jsonl \
    --reference-root references/loco

# 与真实异常集比对 LPIPS / FID / KID
python -m clas quality --synthetic outputs/loco/images/breakfast_box/almonds_missing \
    --real ../data/MVTecLOCO/breakfast_box/test/logical_anomalies \
    --out outputs/eval/quality.json
```

定性上，基线方法会产生结构扭曲、不自然边界与背景伪影，而 CLAS 只改动目标逻辑因素、
保持场景其余部分不变。生成阶段也可以换成开源编辑模型——提示词、VLM 质检标准与掩码
构建完全不变——但与 GPT-Image-2 相比，Qwen-Image-Edit 偶尔引入非预期改动或未完成要求
的编辑，Flux-2 则可能修改指定目标之外的区域。

有两条约定与直觉不同：

* **约束保真度按区域报告。** SSIM 与 PSNR 分别给出目标区内、目标区外、全图三个值。
  全图 SSIM 看起来正常，也可能掩盖"整幅画被重绘"这种失败——而这正是负向约束要
  防的情况。
* **首轮通过率与最终通过率是两个数。** 按约束类别的表用**重试前**的首轮通过率；
  按类别的表用**有限重试后**的最终通过率。

## 消融

三个臂跑同一批匹配用例，因此所有比较都是配对的：

| 臂 | 配置 |
|---|---|
| `full` | 原提示词 + VLM 质检 + 有限重试（`K = 2`） |
| `noneg` | 去掉负约束子句，其余完全相同 |
| `noqc` | 原提示词，单次生成，不质检 |

```bash
python tools/select_cases.py --records outputs/loco/images/*/metadata.jsonl \
    --per-scene 6 --out cases.jsonl
bash scripts/run_ablation.sh
```

报告对连续指标用 Wilcoxon 符号秩检验，对通过率用精确 McNemar 检验，并给出效应量的
bootstrap 置信区间。SSIM 会报，但**不作为主要证据**：在这组实验里它不显著，而 PSNR
与泄漏率显著；只报 SSIM 的结论难以复现。

## 目录结构

```
clas/
  prompts/     提示词库、五段式构造、负约束剥离
  generation/  数据集发现、编辑客户端、异常/正常生成器
  quality/     五维 VLM 质检、有限重试
  masking/     SAM 3 后端、变化提示、四种策略、场景规则
  evaluation/  重叠度、保真度、局部性、FID/KID/LPIPS、统计检验
  cli/         gen · mask · eval · quality · prompts · ablate · report
configs/       MVTec LOCO AD 与 VID-AD 的 YAML 配置
docs/          方法、数据集、掩码、复现说明
tools/         用例挑选、消融报告、审计、掩码一致性
scripts/       端到端脚本
tests/         单元测试（不需要密钥与 GPU）
examples/      示例用例表与负约束剥离核对表
assets/        论文插图（本 README 中渲染）
```

## 测试

```bash
pytest                       # 220 单元测试，无需密钥、无需 GPU
pytest -q tests/test_masking.py
python tools/audit_prompts.py
```

测试完全离线：分割后端有确定性桩实现，质检通过假客户端测试，因此刚克隆下来、
还没有任何密钥时就能先验证代码是好的。

## 数据集

实验在 **MVTec LOCO AD** 与 **VID-AD** 上进行。本仓库不重新分发数据集，请从官方
渠道下载，并按 [docs/datasets.md](docs/datasets.md) 的说明放置。

生成结果按 [docs/datasets.md](docs/datasets.md) 的目录结构组织：每个异常类型一个目录，
图像旁有 `metadata.jsonl`，掩码放在平行的目录树中。掩码章节的图 6 给出了生成异常图
与对应掩码的配对示例。

## 引用

```bibtex
@article{gao2026clas,
  title   = {CLAS: Constraint-Guided Logical Anomaly Synthesis with
             Instruction-Following Editing and VLM-based Quality Control},
  author  = {Gao, Haidong and Lu, Ziqin and Yu, Zhangyi and Lao, Zhengye and
             Tan, Xu and Dang, Yuanjie and Chen, Peng and Liang, Ronghua},
  journal = {Journal of Electronic Imaging},
  year    = {2026}
}
```

## 许可

采用 [MIT 许可证](LICENSE)。随附的提示词库来自作者自己的标注，同样适用该许可。

## 致谢

本工作受国家自然科学基金 62406287 资助。
