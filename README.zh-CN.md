# 用于来源验证与篡改定位的自认证扩散水印

[English](README.md) · **简体中文**

我们提出一种自认证扩散水印方法 SelfAuthDiffusion，利用同一组潜变量系数对嵌入水印并定位篡改。嵌入时，通过保持或交换初始噪声中成对系数的位置来写入比特，每个采样值都原样保留。验证时，用图像专属密钥 κ 和初步解码的载荷重建参考潜变量，再与待检图像的反演潜变量逐位置比较符号。符号不一致的位置为篡改定位提供线索。二次解码再利用得到的篡改概率图降低可疑系数对的权重，从而恢复最终载荷。

## 方法

![SelfAuthDiffusion 方法流程图，依次展示水印嵌入、图像攻击、加权配对差值解码、篡改定位与二次解码。](docs/pipeline.png)

1. **水印嵌入。** 根据密钥 κ，在初始高斯噪声中将正值与负值配对。通过保持或交换每对数值的位置来编码载荷。嵌入前后，每个数值及其出现次数均保持不变。
2. **加权配对差值解码（Weighted Pair Difference Decoding）。** 先通过 DDIM 反演将待检图像映射回潜空间。每个比特由多对潜变量系数共同承载。解码器根据每对系数的原始差值和反演可靠性，对观测到的配对差值加权汇总，得到初步解码的载荷。
3. **篡改定位与二次解码（Rectified Decoding）。** 利用 κ 和初步解码的载荷重建参考潜变量，将其与反演潜变量比较。免训练定位分支（TF）或可训练细化分支（TA）据此估计篡改区域。二次解码复用同一次反演的结果，根据篡改概率降低不可靠系数对的权重，得到最终载荷。

## 快速开始

以下命令均在仓库根目录运行，使用 Python 3.10 或更高版本及支持 CUDA 的 GPU。默认配置使用 Stable Diffusion 2.1-base。若权重已下载到本地，将 `model.pretrained` 设为本地模型目录即可。仓库已附带解码所用的 SD2.1 反演误差校准图。[SD2.1 配置](configs/sd21.yaml)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[diffusion]"
```

### 生成水印图并恢复载荷

第一条命令生成水印图，其中 `--payload-seed 42` 用于在 CPU 上生成示例消息。第二条命令读取同一张图，只传入生成时使用的 `--latent-seed 5` 即可恢复载荷。

```bash
selfauth generate --config configs/sd21.yaml \
  --prompt "a photograph of a lighthouse at sunset" \
  --latent-seed 5 --payload-seed 42 --output outputs/lighthouse.png

selfauth authenticate --config configs/sd21.yaml \
  --image outputs/lighthouse.png --latent-seed 5
```

第二条命令会输出初步解码和二次解码后的比特。如果还要计算比特准确率（BitAcc），可在该命令中加上 `--payload-seed 42`，以嵌入时的消息作为比对目标。

### 定位局部编辑

编辑上一步生成图像中的一处区域，保留图像尺寸和空间对齐关系，并将编辑结果保存为 `outputs/lighthouse_edited.png`。使用同一个密钥对编辑后的图像运行定位。

```bash
selfauth localize --config configs/sd21.yaml \
  --image outputs/lighthouse_edited.png --latent-seed 5 \
  --output outputs/lighthouse_mask.png
```

命令会写出二值篡改掩码和连续得分图 `outputs/lighthouse_mask.score.npy`。默认的 TF 分支使用仓库自带的校准图。运行 TA 分支时，可在 `localize` 或 `authenticate` 中通过 `--checkpoint` 指定最终 SD2.1 定位器权重。该权重目前待公开发布。[权重与校准说明](assets/README.md)

## 实验评测

复现**正文 Table 1 的来源验证协议**时，请提供按原顺序排列的 COCO 提示词 JSON。下面的命令选取索引 7000–7499，分别评测未受攻击的图像（Clean）和九种独立攻击。每个条件使用 500 条正例和 1,500 条混合负例。无水印图像、错误密钥、错误消息和其他用户图像四类各取 375 条。

```bash
python scripts/evaluate.py recovery --config configs/sd21.yaml \
  --prompts prompts.json --start 7000 --num 500 --attacks --multi-negative \
  --output outputs/table1
```

`outputs/table1/summary.json` 汇总 BitAcc、混合负例 ROC-AUC、FPR ≤ 0.1% 时的 TPR，以及各负类单独计算的 AUC。只测 Clean BitAcc 时，去掉 `--attacks` 和 `--multi-negative`。公开版在 CPU 上采样载荷，重新生成图像所得的分数可能与论文归档值有所差异。

| 任务 | 运行方式 |
|---|---|
| 篡改定位 | 向 `python scripts/evaluate.py localization` 提供编辑图像清单。加 `--degraded` 可分别运行正文 Table 2 的四种退化，加 `--checkpoint` 可使用 TA 分支。 |
| 推理耗时 | 运行 `python scripts/evaluate.py speed`，通过 `--branch` 选择 `tf`、`ta` 或 `both`。测试 TA 时需提供权重。 |
| 训练定位器 | 第一阶段从 TAG-WM 作者发布的 DVRD 权重初始化，第二阶段从第一阶段验证集上表现最好的权重初始化。 |

清单格式、攻击强度、指标汇总方式、训练命令和实验性 FLUX.1-schnell 校准流程见[复现指南](docs/REPRODUCE.md)。论文实验使用的软件包版本见[研究环境](requirements/research.txt)。

## 代码导览

| 文件 | 主要内容 |
|---|---|
| [pipeline.py](src/selfauth/pipeline.py) | 端到端流程，包括水印图生成、参考潜变量重建、定位和二次解码 |
| [watermark.py](src/selfauth/watermark.py) | 密钥控制的配对、交换嵌入、加权解码和来源验证分数 |
| [sd21.py](src/selfauth/diffusion/sd21.py) | SD2.1 图像生成与 DDIM 反演 |
| [localization.py](src/selfauth/localization.py) 和 [locator.py](src/selfauth/locator.py) | TF 定位得分与 TA 推理 |
| [evaluate.py](scripts/evaluate.py) 和 [verification.py](src/selfauth/verification.py) | 评测入口与 Table 1 的多负类抽样和指标计算 |

运行测试前，先用 `pip install -e ".[diffusion,dev]"` 安装开发依赖，再在仓库根目录执行 `pytest`。

## 引用

```bibtex
@inproceedings{kong2027selfauth,
  title     = {Self-Authenticating Diffusion Watermarking for Provenance Verification and Tamper Localization},
  author    = {Kong, Xiaoxi and Wu, Jiajie and Chang, Qi and Li, Bin},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 许可证

本项目代码采用 [MIT 许可证](LICENSE)。第三方模型权重遵循各自的许可条款。
