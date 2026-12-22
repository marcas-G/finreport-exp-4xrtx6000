"""
Paired Bootstrap Confidence Intervals (10,000 iterations) & Publication-Ready Markdown/JSON Table Formatters
matching Tables 4-8..4-14 and Tables 5-9..5-15 of the Master's Thesis.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def paired_bootstrap_ci(
    arr_a: list[float] | np.ndarray,
    arr_b: list[float] | np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    scale_pct: bool = True,
) -> dict[str, float]:
    """
    Vectorized 10,000-iteration query-level paired Bootstrap resampling (two-sided 95% CI).
    - If arr_b is None: returns mean and 95% CI of arr_a.
    - If arr_b is provided: returns paired difference (arr_a - arr_b) mean, 95% CI, and two-sided p-value.
    """
    a = np.asarray(arr_a, dtype=np.float64)
    if a.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    mult = 100.0 if scale_pct else 1.0
    a = a * mult

    rng = np.random.default_rng(seed)
    n = a.shape[0]
    # Chunked resampling so memory stays < 32 MB even for N=2000, n_boot=10000
    boot_means = np.empty(n_boot, dtype=np.float64)
    diff = a if arr_b is None else (a - np.asarray(arr_b, dtype=np.float64) * mult)

    step = 1000
    for s in range(0, n_boot, step):
        e = min(n_boot, s + step)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diff[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    if arr_b is None:
        p_val = 0.0
    else:
        p_le = float(np.mean(boot_means <= 0.0))
        p_ge = float(np.mean(boot_means >= 0.0))
        p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "mean": round(float(diff.mean()), 3),
        "ci_low": round(float(ci_low), 3),
        "ci_high": round(float(ci_high), 3),
        "p_value": round(float(p_val), 4),
    }


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None or v == "—":
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    return str(v)


def render_all_markdown_tables(results: dict[str, Any], out_md_path: Path) -> None:
    """
    Renders all Chapter 4 (Tables 4-8..4-14) and Chapter 5 (Tables 5-9..5-15) experimental results
    into clean Markdown tables directly aligned with `硕士学位论文_初稿.md` for one-step backfill.
    """
    lines: list[str] = [
        "# 《面向企业财报的长上下文文本表示与检索研究》第4章与第5章完整实验结果汇总表",
        "",
        f"- 生成模式：`{results.get('mode', 'full_4x_rtx6000')}`",
        f"- 硬件配置：`{results.get('hardware_summary', '4 x NVIDIA Quadro RTX 6000 24GB (FP16 + SDPA)')}`",
        "",
    ]

    ch4 = results.get("chapter4", {})
    if "table_4_8" in ch4:
        t48 = ch4["table_4_8"]
        lines.extend([
            "## 表 4-8 企业财报原子单元七元组事实签名覆盖率与抽检精确率核验表",
            "",
            "| 事实签名维度 | 符号 | 全量原子单元非 `UNK` 覆盖率 (%) | 报表数据行非 `UNK` 覆盖率 (%) | 300 条分层抽检集精确率 (%) | `source_unit_id` 绑定准确率 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        dim_labels = [
            ("公司披露主体", "C"),
            ("报告会计期间", "T"),
            ("规范财务指标", "M"),
            ("业务与组织范围", "S"),
            ("会计核算口径", "A"),
            ("计量单位与量级", "U"),
            ("结构化证据角色", "R"),
        ]
        for label, sym in dim_labels:
            ca = _fmt(t48["coverage_all_pct"].get(sym))
            cr = _fmt(t48["coverage_row_pct"].get(sym))
            ap = _fmt(t48["audit_300_precision_pct"].get(sym))
            sb = "—（词表/版面判定）" if sym in ("M", "R") else _fmt(t48["audit_300_source_bind_acc_pct"].get(sym))
            lines.append(f"| **{label}** | ${sym}$ | {ca} | {cr} | {ap} | {sb} |")
        lines.append("")

    if "table_4_9" in ch4:
        lines.extend([
            "## 表 4-9 不同离线分块与上下文化表示方法在四大主基准上的单阶段粗召回完备性对比结果",
            "",
            "| 离线表示与分块方法 | `DocFinQA-IR` (Test) `Doc-R@5` / `EvidPool-R@20` | `DocFinQA-IR` (跨公司) `EvidPool-R@20` / `MRR@10` | `TAT-QA-IR` (Test) `EvidPool-R@20` / `Scale`子集 | `CFQA-Full` (跨公司) `PagePool-R@20` / `EvidPool-R@20` | `FinConf-Diag` `Doc-R@5` / `EvidPool-R@20` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in ch4["table_4_9"]:
            lines.append(
                f"| {row['label']} | {row['docfinqa_test']} | {row['docfinqa_comp']} | {row['tatqa_test']} | {row['cfqa_comp']} | {row['finconf']} |"
            )
        lines.append("")

    if "table_4_10" in ch4:
        lines.extend([
            "## 表 4-10 不同分块方法的角色闭包覆盖率与混淆安全间隔对比结果",
            "",
            "| 离线表示与分块方法 | `RoleCov` (%) | `DiscCov` (%) | `PolluteRate` (%) | `ConfMargin` | `WinRate` (%) | `IndexRatio` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch4["table_4_10"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['RoleCov'])} | {_fmt(r['DiscCov'])} | {_fmt(r['PolluteRate'])} | {_fmt(r['ConfMargin'], 4)} | {_fmt(r['WinRate'])} | {_fmt(r['IndexRatio'])}$\\times$ |"
            )
        lines.append("")

    if "table_4_11" in ch4:
        lines.extend([
            "## 表 4-11 按样本上下文依赖强度分层的局部非退化与长程消歧增益对比结果",
            "",
            "| 对比方法 | `DocFinQA-IR` 局部自足组 | `DocFinQA-IR` 分散覆盖组 | `DocFinQA-IR` 长程核心组 | `FinConf-Diag` 局部自足组 | `FinConf-Diag` 分散覆盖组 | `FinConf-Diag` 长程混淆核心组 (`EvidPool-R@20` / `WinRate`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch4["table_4_11"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['doc_local'])} | {_fmt(r['doc_disp'])} | {_fmt(r['doc_core'])} | {_fmt(r['fc_local'])} | {_fmt(r['fc_disp'])} | {r['fc_core']} |"
            )
        lines.append("")

    if "table_4_12" in ch4:
        lines.extend([
            "## 表 4-12 子模三元目标核心组件消融与等词元受控干扰上下文抗污染实验结果",
            "",
            "| 实验分组与受控变体名称 | `DocFinQA-IR` `EvidPool-R@20` (%) | `CFQA-Full` `EvidPool-R@20` (%) | `FinConf-Diag` `RoleCov` / `DiscCov` (%) | `FinConf-Diag` `PolluteRate` (%) | `FinConf-Diag` `ConfMargin` / `WinRate` (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch4["table_4_12"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['doc_evid'])} | {_fmt(r['cfqa_evid'])} | {_fmt(r['RoleCov'])} / {_fmt(r['DiscCov'])} | {_fmt(r['PolluteRate'])} | {_fmt(r['ConfMargin'], 4)} / {_fmt(r['WinRate'])} |"
            )
        lines.append("")

    if "table_4_13" in ch4:
        lines.extend([
            "## 表 4-13 固定复合块文本下底层扩窗编码器受控替换与预算膨胀比敏感性对比结果",
            "",
            "| 底层编码底座与窗口预算配置 | 是否需重训 | `DocFinQA-IR` `EvidPool-R@20` (%) | `TAT-QA-IR` (`Scale`) `EvidPool-R@20` (%) | `FinConf-Diag` `ConfMargin` / `WinRate` (%) | `IndexRatio` | 单篇平均耗时 (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch4["table_4_13"]:
            lines.append(
                f"| {r['label']} | {r['retrain']} | {_fmt(r['doc_evid'])} | {_fmt(r['tat_scale'])} | {_fmt(r['ConfMargin'], 4)} / {_fmt(r['WinRate'])} | {_fmt(r['IndexRatio'])}$\\times$ | {_fmt(r['PerReportSec'])} |"
            )
        lines.append("")

    if "table_4_14" in ch4:
        t414 = ch4["table_4_14"]
        lines.extend([
            "## 表 4-14 基于 `source_unit_id` 溯源继承链的四级离线失败归因分布统计表",
            "",
            "| 误差归因层级 | `CFQA-Full` 失败样本数及占比 | `FinConf-Diag` 失败样本数及占比 |",
            "| :--- | :---: | :---: |",
        ])
        stage_names = [
            ("第 I 级：跨页断表与异形排版解析误差", "Stage_I_parse_table"),
            ("第 II 级：结构字段继承与非标科目误差", "Stage_II_fact_inheritance"),
            ("第 III 级：五视图稀疏图或混淆集漏挖", "Stage_III_graph_confounder"),
            ("第 IV 级：单向量池化余弦排序误差", "Stage_IV_single_vec_rank"),
        ]
        for s_lbl, s_key in stage_names:
            c_cnt = t414["cfqa"]["counts"].get(s_key, 0)
            c_pct = _fmt(t414["cfqa"]["ratios_pct"].get(s_key, 0.0))
            f_cnt = t414["finconf"]["counts"].get(s_key, 0)
            f_pct = _fmt(t414["finconf"]["ratios_pct"].get(s_key, 0.0))
            lines.append(f"| **{s_lbl}** | {c_cnt} ({c_pct}%) | {f_cnt} ({f_pct}%) |")
        lines.append("")

    ch5 = results.get("chapter5", {})
    if "table_5_9" in ch5:
        lines.extend([
            "## 表 5-9 四级检索空间下端到端完整证据证书召回率与综合冲突失效率对比结果",
            "",
            "| 对比系统 | `Scope I` 单篇内 `CER@1` / `AnyConfRate` | `Scope II` 同企跨年 `CER@1` / `CER@5` | `Scope III` 同年同业 `CER@1` / `CER@5` | `Scope IV` `DocFinQA-IR` `Doc-R@5` / `CER@5` / `AnyConfRate` | `Scope IV` `CFQA-Full` `Page-CER@5` / `CER@5` / `AnyConfRate` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_9"]:
            lines.append(
                f"| {r['label']} | {r['s1']} | {r['s2']} | {r['s3']} | {r['s4_doc']} | {r['s4_cfqa']} |"
            )
        lines.append("")

    if "table_5_10" in ch5:
        lines.extend([
            "## 表 5-10 开放全库检索下首位证据证书在六个核心事实属性维度上的混淆错误率分解",
            "",
            "| 对比系统 | $\\mathrm{ConfRate}_C$ | $\\mathrm{ConfRate}_T$ | $\\mathrm{ConfRate}_M$ | $\\mathrm{ConfRate}_S$ | $\\mathrm{ConfRate}_A$ | $\\mathrm{ConfRate}_U$ | `ResRate` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_10"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['C'])} | {_fmt(r['T'])} | {_fmt(r['M'])} | {_fmt(r['S'])} | {_fmt(r['A'])} | {_fmt(r['U'])} | {_fmt(r['ResRate'])} |"
            )
        lines.append("")

    if "table_5_11" in ch5:
        lines.extend([
            "## 表 5-11 面向命题 5-1 至命题 5-3 及五级字典序准则的受控消融实验结果",
            "",
            "| 消融编号与受控变体名称 | `DocFinQA-IR` `CER@5` (%) | `CFQA-Full` `CER@5` (%) | `FinConf-Diag` `CER@1` / `AnyConfRate` (%) | `TokPrec@1` (%) | `CompRatio` (%) | $\\overline{\\mathrm{Len}}@1$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_11"]:
            cr_str = "—" if r["CompRatio"] is None else f"{_fmt(r['CompRatio'])}%"
            lines.append(
                f"| {r['label']} | {_fmt(r['doc_cer5'])} | {_fmt(r['cfqa_cer5'])} | {_fmt(r['fc_cer1'])} / {_fmt(r['fc_conf'])} | {_fmt(r['TokPrec@1'])} | {cr_str} | {_fmt(r['AvgLen@1'], 1)} |"
            )
        lines.append("")

    if "table_5_12" in ch5:
        lines.extend([
            "## 表 5-12 单因素反事实最小对查询同步翻转准确率与残缺条件诚实审计结果",
            "",
            "| 对比系统 | 口径翻转 `FlipAcc` | 期间翻转 `FlipAcc` | 主体翻转 `FlipAcc` | 科目翻转 `FlipAcc` | **100对总体 `FlipAcc`** | 残缺集(30问) `PartialAcc` / `MissDiag-F1` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_12"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['flip_A'])} | {_fmt(r['flip_T'])} | {_fmt(r['flip_C'])} | {_fmt(r['flip_M'])} | **{_fmt(r['flip_all'])}** | {r['partial_str']} |"
            )
        lines.append("")

    if "table_5_13" in ch5:
        lines.extend([
            "## 表 5-13 全书三层递进架构纵向阶梯消融与下游冻结读者问答幻觉解耦结果",
            "",
            "| 全栈配置代号 | `DocFinQA-IR` `CER@5` / `AnyConfRate` | `CFQA-Full` `CER@5` / `AnyConfRate` | 下游可答集 `QA-Acc` (`DocFinQA` / `CFQA`) | 下游可答集拒答率 `AbstainRate` | **下游金融编造率 `ConfabRate`** | 残缺集(30问)误编造率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_13"]:
            lines.append(
                f"| {r['label']} | {r['doc_ret']} | {r['cfqa_ret']} | {r['qa_acc']} | {_fmt(r['abstain'])} | **{_fmt(r['confab'])}** | {_fmt(r['part_confab'])} |"
            )
        lines.append("")

    if "table_5_14" in ch5:
        lines.extend([
            "## 表 5-14 `CP-SAT` 规划深度与时限参数敏感性及在线各阶段响应延迟分解结果",
            "",
            "| 在线规划配置 $(M_{\\text{plan}}, T_{\\text{limit}})$ | `CFQA-Full` `CER@5` (%) | 三路粗召回均值 (ms) | `CP-SAT` 均值 / P95 / P99 (ms) | `OPTIMAL` 收敛率 / `FallbackRate` (%) | 动态 CSI 精排耗时 (ms) | 总延迟均值 / P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ch5["table_5_14"]:
            lines.append(
                f"| {r['label']} | {_fmt(r['cer5'])} | {_fmt(r['recall_ms'], 1)} | {_fmt(r['ilp_mean'], 1)} / {_fmt(r['ilp_p95'], 1)} / {_fmt(r['ilp_p99'], 1)} | {_fmt(r['opt_rate'])} / {_fmt(r['fb_rate'])} | {_fmt(r['csi_ms'], 1)} | {_fmt(r['tot_mean'], 1)} / {_fmt(r['tot_p95'], 1)} |"
            )
        lines.append("")

    if "table_5_15" in ch5:
        t515 = ch5["table_5_15"]
        lines.extend([
            "## 表 5-15 在线最小证据证书四级残余误差归因统计与审计判据表",
            "",
            "| 在线误差归因层级 | `DocFinQA-IR` 残余失败占比 | `CFQA-Full` 残余失败占比 |",
            "| :--- | :---: | :---: |",
        ])
        s5_names = [
            ("第 I 级：查询约束与意图槽位解析误差", "Stage_I_query_parse"),
            ("第 II 级：过滤误伤或三路粗召回池漏检", "Stage_II_filter_recall"),
            ("第 III 级：离线签名未知态 `UNK` 互斥残差", "Stage_III_unk_signature"),
            ("第 IV 级：同完整度层级内连续精排残差", "Stage_IV_rank_residual"),
        ]
        for s_lbl, s_key in s5_names:
            d_p = _fmt(t515["docfinqa"]["ratios_pct"].get(s_key, 0.0))
            c_p = _fmt(t515["cfqa"]["ratios_pct"].get(s_key, 0.0))
            lines.append(f"| **{s_lbl}** | {d_p}% | {c_p}% |")
        lines.append("")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_md_path.parent / "full_results_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
