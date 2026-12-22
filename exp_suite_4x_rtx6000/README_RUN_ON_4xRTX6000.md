# 《面向企业财报的长上下文文本表示与检索研究》实验工程运行指南（4 × RTX 6000 24GB 专版）

本实验工程包已包含**第4章与第5章全套算法、基线、消融实验代码**以及**已完成二次重构与校验落盘的五大中英文财报评测数据集（`data/processed/`）**，并针对您的服务器硬件 **`4 × NVIDIA Quadro RTX 6000 (24GB, Turing sm_75)`** 完成了底层精度与并行调度适配。

---

## 一、Turing `sm_75`（4 × RTX 6000 24GB）专项硬件适配说明

1. **严格锁定 `FP16 + FP32 池化升维`（禁用 `BF16`）**：Quadro RTX 6000 属于 Turing 架构（`sm_75`），无原生 `BF16` Tensor Core 硬件加速。代码全链路强制采用 `torch.float16` 前向推理，并在长序列均值/末词元池化与 $L_2$ 归一化前即时升维至 `torch.float32`，彻底规避 8k/16k 长序列 `FP16` 累加溢出风险。
2. **原生 `PyTorch SDPA` 线性显存注意力（禁止安装 `flash-attn` v2）**：`flash-attn` v2 仅支持 Ampere（`sm_80+`）及以上显卡。工程默认启用 PyTorch 2.2+ 原生 `attn_implementation="sdpa"`（Memory-Efficient Attention），且在启动脚本中自动声明 `VLLM_ATTENTION_BACKEND=XFORMERS`。
3. **四卡（`4 × 24GB = 96GB`）并行负载均衡**：
   - 嵌入与重排模型（`dwzhu/e5rope-base`、`intfloat/e5-mistral-7b-instruct`、`BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`）：单卡显存峰值 $\le 18.5\text{ GB} < 24\text{ GB}$，自动开启 **4 卡数据并行（4-Way Data Parallel）** 分片编码；
   - 冻结生成读者与 SetR 选集模型（`Qwen/Qwen2.5-14B-Instruct`，FP16 权重约 $28.5\text{ GB}$）：自动启用 **双实例 `TP=2` 张量并行**（实例 A 绑定 `GPU 0,1`，实例 B 绑定 `GPU 2,3`），若服务器未安装 `vllm`，自动无缝回退至 HuggingFace `transformers + accelerate (device_map="auto")` 多卡推理，绝不中断实验。

---

## 二、服务器三步一键运行流程

将 `finreport_exp_4x_rtx6000_bundle.tar.gz` 上传至服务器剩余空间 $\ge 100\text{ GB}$ 的工作目录后，依次执行以下三条命令：

### 第 1 步：解压归档包并进入工程目录
```bash
tar -xzf finreport_exp_4x_rtx6000_bundle.tar.gz
cd finreport_exp_4x_rtx6000_bundle/exp_suite_4x_rtx6000
```

### 第 2 步：安装 Python 依赖环境（建议使用 Python 3.10 ~ 3.12 虚拟环境）
```bash
pip install --upgrade pip
pip install -r requirements.txt

# 【可选加速】若服务器 CUDA >= 12.1，可额外安装 vllm 以加速第5章 Qwen2.5-14B 双实例 TP=2 推理
# （不装也能自动通过 accelerate 多卡运行；切勿安装 flash-attn！）
# pip install "vllm>=0.6.3"
```

### 第 3 步：在 `tmux` 或 `nohup` 中一键启动全套实验
```bash
# 方式 A：使用 tmux（推荐，随时可重连查看实时进度）
tmux new -s finexp
bash run_all_4x_rtx6000.sh

# 方式 B：后台 nohup 运行
# nohup bash run_all_4x_rtx6000.sh > run_master.out 2>&1 &
# tail -f run_master.out
```

`run_all_4x_rtx6000.sh` 将全自动依次完成：
1. **自动拉取 5 个开源模型权重**（优先走国内高速源 `ModelScope`，自动回退 `hf-mirror.com` 与官方 `HuggingFace`，支持断点续传，缓存在 `./models_cache/`）；
2. **20 秒全链路冒烟自检**（`--smoke-test`，先验证 OR-Tools `CP-SAT`、`rank-bm25`、数据集路径与 14 张表渲染器全部正常）；
3. **正式执行第4章（表 4-8 至表 4-14）与第5章（表 5-9 至表 5-15）全部主实验、九大/八大基线、受控消融（A1—A8、B1—B4、C1—C8、M0—M5）、100 对反事实翻转与 10,000 次配对 Bootstrap 显著性检验**；
4. **自动打包回传结果压缩包** `finreport_results_to_send_back.tar.gz`（体积 `< 5 MB`）。

---

## 三、分阶段单独运行与断点续跑命令（按需选用）

```bash
# 仅下载/校验 5 个开源模型权重
python3 scripts/download_models.py

# 仅运行第4章全部实验（表 4-8 ~ 表 4-14）
python3 run_experiments.py --stage ch4 --resume

# 仅运行第5章全部实验（表 5-9 ~ 表 5-15）
python3 run_experiments.py --stage ch5 --resume
```

---

## 四、跑完后只需拷回什么文件？

实验全部结束后，只需将工程目录下自动生成的轻量级结果包拷回本机：
- **`finreport_results_to_send_back.tar.gz`**（内含 `results/ALL_CH4_CH5_TABLES.md` 全部 14 张已排版 Markdown 表格、`results/full_results_summary.json` 完整数值与 Bootstrap 95% 置信区间，以及运行日志）。

将其放到本机任意目录发给我，即可一次性精确回填《硕士学位论文_初稿.md》第4章与第5章所有 `[待回填]` 单元格并完成实验结论文字定稿！
