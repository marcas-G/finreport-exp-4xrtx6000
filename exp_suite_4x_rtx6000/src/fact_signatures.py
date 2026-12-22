"""
Unified Bilingual Seven-Tuple Financial Fact Signature Extractor & Symmetric Query Constraint Parser.
Covers:
- Table 4-2 & Table 4-3: Fact(u) = <C, T, M, S, A, U, R> with 3-tier structural fallback & source_unit_id
- Eq. (5-1) & Table 5-2: Dual-threshold query constraint parser + 5-intent slot-indexed required roles & exemptions
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# 1. Chinese CAS Statutory Metrics (aligned with enrich_cfqa_fact_signatures.py)
ZH_CANONICAL_METRICS: list[tuple[str, list[str]]] = [
    ("扣非净利润", ["扣除非经常性损益的净利润", "扣除非经常性损益后的净利润", "扣非后净利润", "扣非净利润"]),
    ("归母净利润", ["归属于上市公司股东的净利润", "归属于母公司所有者的净利润", "归属于母公司股东的净利润", "归母净利润"]),
    ("少数股东损益", ["少数股东损益"]),
    ("净利润", ["持续经营净利润", "终止经营净利润", "净利润"]),
    ("营业总收入", ["营业总收入"]),
    ("营业收入", ["主营业务收入", "其他业务收入", "营业收入", "营收"]),
    ("利息净收入", ["利息净收入", "利息收入", "利息支出"]),
    ("手续费及佣金净收入", ["手续费及佣金净收入", "手续费及佣金收入", "手续费及佣金支出"]),
    ("已赚保费", ["已赚保费", "保险服务收入"]),
    ("营业总成本", ["营业总成本"]),
    ("营业成本", ["主营业务成本", "其他业务成本", "营业成本"]),
    ("税金及附加", ["税金及附加"]),
    ("销售费用", ["销售费用"]),
    ("管理费用", ["管理费用", "业务及管理费"]),
    ("研发费用", ["研发费用", "研发投入金额", "研发投入", "研发支出"]),
    ("财务费用", ["财务费用"]),
    ("其他收益", ["其他收益"]),
    ("投资收益", ["对联营企业和合营企业的投资收益", "投资收益"]),
    ("公允价值变动收益", ["公允价值变动收益", "公允价值变动损益"]),
    ("信用减值损失", ["信用减值损失"]),
    ("资产减值损失", ["资产减值损失"]),
    ("资产处置收益", ["资产处置收益"]),
    ("营业利润", ["营业利润"]),
    ("营业外收入", ["营业外收入"]),
    ("营业外支出", ["营业外支出"]),
    ("利润总额", ["利润总额"]),
    ("所得税费用", ["所得税费用"]),
    ("其他综合收益", ["其他综合收益"]),
    ("综合收益总额", ["综合收益总额"]),
    ("基本每股收益", ["基本每股收益", "每股收益"]),
    ("稀释每股收益", ["稀释每股收益"]),
    ("货币资金", ["货币资金", "现金及存放中央银行款项"]),
    ("交易性金融资产", ["交易性金融资产", "衍生金融资产"]),
    ("应收票据", ["应收票据"]),
    ("应收账款", ["应收账款"]),
    ("预付款项", ["预付款项"]),
    ("其他应收款", ["其他应收款"]),
    ("存货", ["存货"]),
    ("合同资产", ["合同资产"]),
    ("流动资产合计", ["流动资产合计"]),
    ("长期股权投资", ["长期股权投资"]),
    ("固定资产", ["固定资产"]),
    ("在建工程", ["在建工程"]),
    ("使用权资产", ["使用权资产"]),
    ("无形资产", ["无形资产"]),
    ("商誉", ["商誉"]),
    ("递延所得税资产", ["递延所得税资产"]),
    ("非流动资产合计", ["非流动资产合计"]),
    ("发放贷款和垫款", ["发放贷款和垫款"]),
    ("资产总计", ["资产总计", "资产总额", "总资产"]),
    ("短期借款", ["短期借款"]),
    ("应付票据", ["应付票据"]),
    ("应付账款", ["应付账款"]),
    ("合同负债", ["合同负债", "预收款项"]),
    ("吸收存款", ["吸收存款"]),
    ("应付职工薪酬", ["应付职工薪酬"]),
    ("应交税费", ["应交税费"]),
    ("流动负债合计", ["流动负债合计"]),
    ("长期借款", ["长期借款"]),
    ("应付债券", ["应付债券"]),
    ("租赁负债", ["租赁负债"]),
    ("预计负债", ["预计负债"]),
    ("递延收益", ["递延收益"]),
    ("递延所得税负债", ["递延所得税负债"]),
    ("非流动负债合计", ["非流动负债合计"]),
    ("负债合计", ["负债合计", "负债总额", "总负债"]),
    ("实收资本(股本)", ["实收资本", "股本"]),
    ("资本公积", ["资本公积"]),
    ("盈余公积", ["盈余公积"]),
    ("未分配利润", ["未分配利润"]),
    ("少数股东权益", ["少数股东权益"]),
    ("所有者权益", ["归属于上市公司股东的净资产", "归属于母公司所有者权益合计", "所有者权益合计", "股东权益合计", "净资产"]),
    ("经营现金流净额", ["经营活动产生的现金流量净额", "经营现金流量净额", "经营现金流净额"]),
    ("投资现金流净额", ["投资活动产生的现金流量净额", "投资现金流净额"]),
    ("筹资现金流净额", ["筹资活动产生的现金流量净额", "筹资现金流净额"]),
    ("现金净增加额", ["现金及现金等价物净增加额", "期末现金及现金等价物余额"]),
    ("毛利率", ["销售毛利率", "综合毛利率", "毛利率"]),
    ("净利率", ["销售净利率", "净利率"]),
    ("净资产收益率", ["扣非后加权平均净资产收益率", "加权平均净资产收益率", "净资产收益率", "ROE"]),
    ("资产负债率", ["资产负债率"]),
    ("流动比率", ["流动比率", "速动比率"]),
    ("资本充足率", ["核心一级资本充足率", "一级资本充足率", "资本充足率", "不良贷款率", "拨备覆盖率"]),
    ("现金分红", ["现金分红金额", "现金分红总额", "派发现金红利", "现金分红", "股利支付率"]),
    ("前五大客户销售额", ["前五名客户合计销售金额", "前五名客户销售额", "前五大客户", "前五名客户"]),
    ("前五大供应商采购额", ["前五名供应商合计采购金额", "前五名供应商采购额", "前五大供应商", "前五名供应商"]),
    ("研发人员数量", ["研发人员数量", "研发人员占比", "员工总数", "在职员工的数量"]),
    ("产销量与库存", ["生产量", "销售量", "库存量", "产能利用率"]),
    ("非经常性损益", ["非经常性损益合计", "计入当期损益的政府补助", "政府补助"]),
]

# 2. English US-GAAP / IFRS Canonical Metrics for DocFinQA-IR & TAT-QA-IR
EN_CANONICAL_METRICS: list[tuple[str, list[str]]] = [
    ("net_revenue", ["total net revenue", "net revenues", "net revenue", "total revenues", "total revenue", "net sales", "operating revenues", "revenues", "revenue"]),
    ("cost_of_revenue", ["cost of goods sold", "cost of sales", "cost of revenues", "cost of revenue", "operating expenses", "total operating expenses"]),
    ("gross_profit", ["gross profit", "gross margin"]),
    ("rd_expense", ["research and development", "r&d expense", "r&d"]),
    ("sga_expense", ["selling, general and administrative", "sg&a", "general and administrative", "marketing and sales"]),
    ("operating_income", ["operating income", "income from operations", "operating profit", "ebitda", "adjusted ebitda", "ebit"]),
    ("interest_expense", ["interest expense", "net interest income", "interest income"]),
    ("income_tax", ["income tax expense", "provision for income taxes", "effective tax rate", "income taxes"]),
    ("net_income", ["net income attributable to", "net earnings", "net income", "net loss", "profit for the year"]),
    ("eps", ["diluted earnings per share", "basic earnings per share", "earnings per share", "eps"]),
    ("cash_and_equivalents", ["cash and cash equivalents", "cash and marketable securities"]),
    ("accounts_receivable", ["accounts receivable", "trade receivables"]),
    ("inventory", ["inventories", "inventory"]),
    ("goodwill_intangibles", ["goodwill impairment", "goodwill", "intangible assets"]),
    ("property_plant_equip", ["property, plant and equipment", "capital expenditures", "capex", "fixed assets"]),
    ("total_assets", ["total assets", "total current assets"]),
    ("accounts_payable", ["accounts payable", "accrued liabilities"]),
    ("total_debt", ["long-term debt", "short-term debt", "total debt", "senior notes", "borrowings", "lease liabilities"]),
    ("total_liabilities", ["total liabilities", "total current liabilities"]),
    ("shareholders_equity", ["stockholders' equity", "shareholders' equity", "total equity", "retained earnings"]),
    ("operating_cash_flow", ["cash provided by operating activities", "operating cash flow", "cash flows from operating activities", "free cash flow"]),
    ("investing_cash_flow", ["cash used in investing activities", "cash flows from investing activities"]),
    ("financing_cash_flow", ["cash used in financing activities", "cash flows from financing activities"]),
    ("dividends_repurchases", ["dividends per share", "cash dividends", "share repurchases", "stock repurchases", "dividend"]),
    ("shares_outstanding", ["weighted-average shares", "common shares outstanding", "diluted shares"]),
    ("backlog_orders", ["backlog", "remaining performance obligations", "deferred revenue", "contract liabilities"]),
    ("headcount", ["number of employees", "full-time employees", "headcount"]),
    ("payment_volume", ["payment volume", "transaction volume", "assets under management", "aum"]),
]

UNIT_DIMENSION_MAP: dict[str, str] = {
    "元": "currency_cny",
    "人民币元": "currency_cny",
    "千元": "currency_cny",
    "人民币千元": "currency_cny",
    "万元": "currency_cny",
    "人民币万元": "currency_cny",
    "百万元": "currency_cny",
    "人民币百万元": "currency_cny",
    "亿元": "currency_cny",
    "人民币亿元": "currency_cny",
    "usd": "currency_usd",
    "thousand": "currency_usd",
    "thousands": "currency_usd",
    "million": "currency_usd",
    "millions": "currency_usd",
    "billion": "currency_usd",
    "billions": "currency_usd",
    "percent": "ratio_pct",
    "%": "ratio_pct",
    "百分点": "ratio_pct",
}


def are_units_dimension_incompatible(u1: str, u2: str) -> bool:
    """Hard conflict on Unit U triggers when non-UNK dimensions are incompatible or scale explicitly clashes in non-convertible context."""
    if not u1 or not u2 or u1 == "UNK" or u2 == "UNK":
        return False
    if u1 == u2:
        return False
    d1 = UNIT_DIMENSION_MAP.get(u1.lower(), u1.lower())
    d2 = UNIT_DIMENSION_MAP.get(u2.lower(), u2.lower())
    return d1 != d2


def extract_en_unit_scale(text: str) -> tuple[str, float]:
    low = text.lower()
    if "in billions" in low or "($ in billions)" in low or "$ in billions" in low:
        return "billion", 0.92
    if "in millions" in low or "($ in millions)" in low or "$ in millions" in low or "(in $ millions)" in low:
        return "million", 0.92
    if "in thousands" in low or "($ in thousands)" in low or "$ in thousands" in low:
        return "thousand", 0.92
    if re.search(r"\b\d+(\.\d+)?\s*%", low) or "percentage" in low or "in percent" in low:
        return "percent", 0.80
    if re.search(r"\$\s*\d[\d,.]*\s*billion", low):
        return "billion", 0.88
    if re.search(r"\$\s*\d[\d,.]*\s*million", low):
        return "million", 0.88
    if re.search(r"\$\s*\d[\d,.]*\s*thousand", low):
        return "thousand", 0.88
    return "UNK", 0.0


def extract_en_metric(text: str) -> tuple[str, float]:
    low = text.lower()
    for canon, aliases in EN_CANONICAL_METRICS:
        for al in aliases:
            if al in low:
                return canon, 0.90
    return "UNK", 0.0


def extract_en_periods(text: str, fallback_year: str) -> tuple[str, float, bool]:
    years = sorted(set(re.findall(r"\b(199\d|20[0-2]\d)\b", text)))
    if len(years) == 1:
        return years[0], 0.92, True
    if len(years) > 1:
        # Multi-period comparative row/sentence: preserve joined tag (Table 4-3 dual-period rule)
        return "|".join(years[-3:]), 0.90, True
    if fallback_year and fallback_year not in ("UNK", "None", ""):
        return str(fallback_year), 0.78, False
    return "UNK", 0.0, False


def build_or_load_english_facts(dataset_dir: Path, force_rebuild: bool = False) -> dict[str, dict[str, Any]]:
    """Deterministically build & cache 7-tuple Fact(u) for docfinqa_ir or tatqa_ir."""
    cache_path = dataset_dir / "facts.jsonl"
    if cache_path.exists() and not force_rebuild:
        facts: dict[str, dict[str, Any]] = {}
        with cache_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    obj = json.loads(line)
                    facts[obj["unit_id"]] = obj
        return facts

    units_by_report: dict[str, list[dict[str, Any]]] = {}
    with (dataset_dir / "units.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                u = json.loads(line)
                units_by_report.setdefault(u["report_id"], []).append(u)

    all_facts: dict[str, dict[str, Any]] = {}
    with cache_path.open("w", encoding="utf-8") as out_fp:
        for rep_id, u_list in units_by_report.items():
            u_list.sort(key=lambda x: int(x.get("order", 0)))
            header_map: dict[str, dict[str, Any]] = {}
            last_header_uid: str | None = None
            last_header_unit: str = "UNK"
            last_header_period: str = "UNK"

            for u in u_list:
                uid = u["unit_id"]
                utype = u.get("unit_type", "paragraph")
                txt = u.get("text", "")
                low = txt.lower()
                comp = str(u.get("company", rep_id.split("_")[1] if "_" in rep_id else rep_id))
                fyear = str(u.get("fiscal_year", "UNK"))
                sec_path = str(u.get("section_path", "Root"))

                if utype == "table_header":
                    header_map[uid] = u
                    last_header_uid = uid
                    hu, _ = extract_en_unit_scale(txt)
                    hp, _, _ = extract_en_periods(txt, fyear)
                    last_header_unit = hu
                    last_header_period = hp

                # Period T
                t_val, t_conf, t_explicit = extract_en_periods(txt, fyear)
                t_src = uid if t_explicit else f"{rep_id}_meta"
                h_ref = u.get("header_unit_id")
                if not t_explicit and h_ref and h_ref not in ("None", None) and h_ref in header_map:
                    hp, _, hp_exp = extract_en_periods(header_map[h_ref]["text"], fyear)
                    if hp_exp:
                        t_val, t_conf, t_src = hp, 0.88, h_ref
                elif not t_explicit and utype == "table_row" and last_header_uid and last_header_period != "UNK":
                    t_val, t_conf, t_src = last_header_period, 0.86, last_header_uid

                # Unit U
                u_val, u_conf = extract_en_unit_scale(txt)
                u_src: str | None = uid if u_val != "UNK" else None
                if u_val == "UNK" and utype == "table_row":
                    if h_ref and h_ref not in ("None", None) and h_ref in header_map:
                        hu, hconf = extract_en_unit_scale(header_map[h_ref]["text"])
                        if hu != "UNK":
                            u_val, u_conf, u_src = hu, hconf, h_ref
                    elif last_header_uid and last_header_unit != "UNK":
                        u_val, u_conf, u_src = last_header_unit, 0.86, last_header_uid

                # Metric M
                m_val, m_conf = extract_en_metric(txt)

                # Basis A & Scope S
                a_val, a_conf, a_src = "UNK", 0.0, None
                if "consolidated" in low or "consolidated" in sec_path.lower():
                    a_val, a_conf, a_src = "consolidated", 0.90, uid
                elif "parent company" in low or "unconsolidated" in low:
                    a_val, a_conf, a_src = "parent_only", 0.90, uid
                elif "restated" in low or "as adjusted" in low:
                    a_val, a_conf, a_src = "adjusted_restated", 0.85, uid

                s_val, s_conf, s_src = "UNK", 0.0, None
                if "segment" in low or "segment" in sec_path.lower():
                    s_val, s_conf, s_src = f"segment:{sec_path[:24]}", 0.84, uid
                elif a_val == "consolidated":
                    s_val, s_conf, s_src = "group_consolidated", 0.82, uid

                # Roles R (subset of 9 canonical roles)
                roles: list[str] = []
                has_num = bool(re.search(r"\b\d[\d,.]*\b", txt))
                if utype == "table_header":
                    roles.append("header")
                if utype == "table_row" and has_num:
                    roles.append("value")
                elif has_num and m_val != "UNK":
                    roles.append("value")
                if t_explicit:
                    roles.append("period")
                if u_val != "UNK":
                    roles.append("unit")
                if s_val != "UNK":
                    roles.append("scope")
                if utype == "footnote" or "note " in low:
                    roles.append("note")
                if any(k in low for k in ["primar", "due to", "driven by", "attributable to", "because", "increase in", "decrease in"]):
                    roles.append("reason")
                if any(k in low for k in ["compared to", "versus", "prior year", "change", "%"]) or "|" in t_val:
                    roles.append("comparison")
                if any(k in low for k in ["accounting polic", "defined as", "recogniz", "topic 606", "asc "]):
                    roles.append("definition")
                if not roles:
                    roles.append("note" if utype == "footnote" else "scope")

                fact_obj = {
                    "unit_id": uid,
                    "report_id": rep_id,
                    "C": comp,
                    "T": t_val,
                    "M": m_val,
                    "S": s_val,
                    "A": a_val,
                    "U": u_val,
                    "R": sorted(set(roles)),
                    "source_unit_id": {
                        "C": f"{rep_id}_meta",
                        "T": t_src,
                        "A": a_src,
                        "U": u_src,
                        "S": s_src,
                    },
                    "confidence": {
                        "C": 1.0,
                        "T": round(t_conf, 2),
                        "M": round(m_conf, 2),
                        "S": round(s_conf, 2),
                        "A": round(a_conf, 2),
                        "U": round(u_conf, 2),
                    },
                }
                all_facts[uid] = fact_obj
                out_fp.write(json.dumps(fact_obj, ensure_ascii=False) + "\n")
    return all_facts


def split_period_tags(fact_t: str) -> set[str]:
    if not fact_t or fact_t == "UNK":
        return set()
    return {p.strip() for p in re.split(r"[|,]", str(fact_t)) if p.strip() and p.strip() != "UNK"}


def periods_overlap_or_match(fact_t: str, target_t: str | set[str]) -> bool:
    f_set = split_period_tags(fact_t)
    if not f_set:
        return False
    if isinstance(target_t, set):
        return bool(f_set & target_t)
    t_set = split_period_tags(str(target_t))
    return bool(f_set & t_set)


def check_pairwise_hard_conflict(
    f1: dict[str, Any],
    f2: dict[str, Any],
    exempt_dims: set[str] | None = None,
    exempt_slots: dict[str, set[str]] | None = None,
) -> bool:
    """
    Table 4-3 & Table 5-2 pairwise hard conflict indicator c_ij in {0, 1}.
    Checks {C, T, M, S, A, U} for non-UNK incompatible values, respecting Table 5-2 slot exemptions.
    """
    exempt_dims = exempt_dims or set()
    exempt_slots = exempt_slots or {}

    for dim in ("C", "T", "M", "S", "A"):
        v1, v2 = str(f1.get(dim, "UNK")), str(f2.get(dim, "UNK"))
        if v1 == "UNK" or v2 == "UNK":
            continue
        if dim == "T":
            s1, s2 = split_period_tags(v1), split_period_tags(v2)
            if s1 & s2:
                continue
            if "T" in exempt_dims:
                allowed = exempt_slots.get("T", set())
                if not allowed or ((s1 <= allowed or bool(s1 & allowed)) and (s2 <= allowed or bool(s2 & allowed))):
                    continue
            return True
        else:
            if v1 == v2:
                continue
            if dim in exempt_dims:
                allowed = exempt_slots.get(dim, set())
                if not allowed or (v1 in allowed and v2 in allowed):
                    continue
            return True

    if are_units_dimension_incompatible(str(f1.get("U", "UNK")), str(f2.get("U", "UNK"))):
        return True
    return False


def field_diff_count_and_dims(f1: dict[str, Any], f2: dict[str, Any]) -> tuple[int, list[str]]:
    """Eq. (4-4): count known non-UNK differing core attributes in F = {C, T, M, S, A, U}."""
    diffs: list[str] = []
    for dim in ("C", "T", "M", "S", "A", "U"):
        v1, v2 = str(f1.get(dim, "UNK")), str(f2.get(dim, "UNK"))
        if v1 == "UNK" or v2 == "UNK":
            continue
        if dim == "T":
            if not (split_period_tags(v1) & split_period_tags(v2)):
                diffs.append("T")
        else:
            if v1 != v2:
                diffs.append(dim)
    return len(diffs), diffs


def parse_query_constraints(
    question: str,
    known_companies: list[str],
    lang: str = "zh",
    tau_h: float = 0.80,
    tau_l: float = 0.50,
) -> dict[str, Any]:
    """
    Section 5.2.1 Eq. (5-1) & Table 5-2:
    Purely text-driven dual-threshold query constraint parser (NEVER peaks at ground-truth qrels or metadata!).
    Returns G_q (list of {dim, val, conf, weight, is_hard}), R_q (slot-indexed required roles),
    exempt_dims, exempt_slots, and detected intent.
    """
    q_norm = question.strip()
    q_low = q_norm.lower()
    q_nosp = q_norm.replace(" ", "")

    constraints: list[dict[str, Any]] = []
    # 1. Company C
    matched_companies: list[str] = []
    for comp in sorted(known_companies, key=len, reverse=True):
        if not comp or comp == "UNK":
            continue
        if (lang == "zh" and comp in q_nosp) or (lang == "en" and re.search(r"\b" + re.escape(comp.lower()) + r"\b", q_low)):
            matched_companies.append(comp)
    # Deduplicate substrings
    filtered_comps: list[str] = []
    for c in matched_companies:
        if not any(c != other and c in other for other in matched_companies):
            filtered_comps.append(c)

    # 2. Period T
    years = sorted(set(re.findall(r"(199\d|20[0-2]\d)", q_norm)))

    # 3. Metric M
    m_val, m_conf = ("UNK", 0.0)
    if lang == "zh":
        for canon, aliases in ZH_CANONICAL_METRICS:
            for al in aliases:
                if al in q_nosp:
                    m_val, m_conf = canon, (0.92 if len(al) >= 4 else 0.76)
                    break
            if m_val != "UNK":
                break
    else:
        m_val, m_conf = extract_en_metric(q_norm)

    # 4. Accounting Basis A & Scope S
    a_val, a_conf = "UNK", 0.0
    s_val, s_conf = "UNK", 0.0
    if lang == "zh":
        if "母公司" in q_nosp and "归属于母公司" not in q_nosp and "归母" not in q_nosp:
            a_val, a_conf = "母公司报表口径", 0.95
            s_val, s_conf = "母公司本部", 0.85
        elif "合并报表" in q_nosp or "合并财务报表" in q_nosp or "合并口径" in q_nosp:
            a_val, a_conf = "合并报表口径", 0.95
            s_val, s_conf = "集团整体", 0.82
        if any(k in q_nosp for k in ["板块", "分部", "分产品", "分行业", "业务"]):
            if s_val == "UNK":
                s_val, s_conf = "特定业务分部", 0.68
    else:
        if "parent company" in q_low or "unconsolidated" in q_low:
            a_val, a_conf = "parent_only", 0.92
        elif "consolidated" in q_low:
            a_val, a_conf = "consolidated", 0.92
        if "segment" in q_low or "division" in q_low:
            s_val, s_conf = "segment", 0.70

    # 5. Intent classification & Table 5-2 slot-indexed required roles
    exempt_dims: set[str] = set()
    exempt_slots: dict[str, set[str]] = {}
    intents: list[str] = []

    is_reason = any(k in q_low for k in ["原因", "驱动", "为什么", "为何", "归因", "所致", "why", "driver", "cause", "reason", "attributable"])
    is_policy = any(k in q_low for k in ["会计政策", "确认准则", "折旧", "摊销", "核算口径", "合并范围", "policy", "method", "topic 606", "asc ", "depreciation"])
    is_trend = len(years) >= 3 or any(k in q_low for k in ["趋势", "演变", "连续", "历年", "trend", "trajectory"])
    is_cmp = (len(years) == 2) or (len(filtered_comps) >= 2) or any(
        k in q_low for k in ["同比", "环比", "增长率", "变动", "变化", "增减", "对比", "相比", "差额", "change", "growth", "percentage change", "difference", "compared", "versus", "vs"]
    )

    if is_policy:
        intents.append("Policy")
    if is_trend:
        intents.append("Trend")
    elif is_cmp:
        intents.append("Comparison")
    if is_reason:
        intents.append("Reason")
    if not intents or any(k in q_low for k in ["多少", "金额", "具体", "列举", "what is", "how much", "amount", "value"]):
        if "Value" not in intents and not is_policy:
            intents.insert(0, "Value")

    primary_intent = intents[0]

    # Populate constraints G_q with dual thresholds
    if len(filtered_comps) == 1:
        constraints.append({"dim": "C", "val": filtered_comps[0], "conf": 0.96, "weight": 1.0, "is_hard": True})
    elif len(filtered_comps) >= 2:
        exempt_dims.add("C")
        exempt_slots["C"] = set(filtered_comps)
        for c in filtered_comps:
            constraints.append({"dim": "C", "val": c, "conf": 0.92, "weight": 0.9, "is_hard": True})

    if len(years) == 1 and not is_cmp:
        constraints.append({"dim": "T", "val": years[0], "conf": 0.96, "weight": 1.0, "is_hard": True})
    elif len(years) == 1 and is_cmp:
        # YoY comparison implies current year and prior year (tau, tau-1) are in target slot domain Omega_T!
        y_int = int(years[0])
        slot_years = {str(y_int), str(y_int - 1)}
        exempt_dims.add("T")
        exempt_slots["T"] = slot_years
        constraints.append({"dim": "T", "val": years[0], "conf": 0.95, "weight": 1.0, "is_hard": True})
    elif len(years) >= 2:
        exempt_dims.add("T")
        exempt_slots["T"] = set(years)
        for y in years:
            constraints.append({"dim": "T", "val": y, "conf": 0.95, "weight": 0.9, "is_hard": True})

    if m_val != "UNK" and m_conf >= tau_l:
        is_h = m_conf >= tau_h
        constraints.append({"dim": "M", "val": m_val, "conf": m_conf, "weight": 1.0 if is_h else 0.7, "is_hard": is_h})

    if a_val != "UNK" and a_conf >= tau_l:
        is_h = a_conf >= tau_h
        constraints.append({"dim": "A", "val": a_val, "conf": a_conf, "weight": 1.0 if is_h else 0.7, "is_hard": is_h})

    if s_val != "UNK" and s_conf >= tau_l:
        is_h = s_conf >= tau_h
        constraints.append({"dim": "S", "val": s_val, "conf": s_conf, "weight": 0.9 if is_h else 0.65, "is_hard": is_h})

    # Fine-grained disclosure granularity / named-entity sub-premises explicitly requested in query text
    if lang == "zh":
        if any(k in q_nosp for k in ["分月度", "单月", "逐月", "各月"]):
            constraints.append({"dim": "GRANULARITY", "val": "monthly_breakdown", "conf": 0.92, "weight": 1.0, "is_hard": True})
        if ("前五大供应商" in q_nosp or "前五名供应商" in q_nosp or "前五大客户" in q_nosp or "前五名客户" in q_nosp) and (
            "名称" in q_nosp or "实名" in q_nosp or "名单" in q_nosp
        ):
            constraints.append({"dim": "DISCLOSURE_DETAIL", "val": "named_top5_counterparty", "conf": 0.90, "weight": 0.95, "is_hard": True})
        if "是否实施现金分红" in q_nosp and ("分红金额" in q_nosp or "分红率" in q_nosp):
            constraints.append({"dim": "DISCLOSURE_DETAIL", "val": "positive_cash_dividend_detail", "conf": 0.85, "weight": 0.85, "is_hard": True})

    # Slot-indexed required roles R_q (Table 5-2)
    req_roles: dict[str, float] = {}
    if "Policy" in intents:
        req_roles.update({"definition": 0.85, "scope": 0.60, "note": 0.60})
    if "Trend" in intents and len(years) >= 2:
        for y in years:
            req_roles[f"value({y})"] = 0.75
            req_roles[f"period({y})"] = 0.55
        req_roles["unit"] = 0.60
        req_roles["scope"] = 0.55
    elif "Comparison" in intents:
        if "T" in exempt_slots and len(exempt_slots["T"]) >= 2:
            for y in sorted(exempt_slots["T"]):
                req_roles[f"value({y})"] = 0.75
                req_roles[f"period({y})"] = 0.55
        else:
            req_roles["value"] = 0.80
            req_roles["period"] = 0.60
        req_roles["unit"] = 0.60
        req_roles["comparison"] = 0.65
    if "Value" in intents and "Comparison" not in intents and "Trend" not in intents:
        req_roles.update({"value": 0.85, "period": 0.60, "unit": 0.65, "scope": 0.55})
    if "Reason" in intents:
        req_roles.setdefault("value", 0.75)
        req_roles["reason"] = 0.85

    return {
        "primary_intent": primary_intent,
        "intents": intents,
        "constraints": constraints,
        "required_roles": req_roles,
        "exempt_dims": exempt_dims,
        "exempt_slots": exempt_slots,
        "filter_company": filtered_comps[0] if len(filtered_comps) == 1 else None,
        "filter_year": years[0] if (len(years) == 1 and not is_cmp and not is_trend) else None,
    }


def check_unit_resolves_diff(
    unit_obj: dict[str, Any],
    unit_fact: dict[str, Any],
    target_fact: dict[str, Any],
    diff_dims: list[str],
) -> bool:
    """
    Eq. (4-7) & Table 5-3 d_in:
    Returns True iff conflict-free unit u explicitly attests target_fact's value on at least one dimension k in diff_dims.
    """
    if check_pairwise_hard_conflict(unit_fact, target_fact):
        return False
    txt = str(unit_obj.get("text", ""))
    low = txt.lower()
    sec = str(unit_obj.get("section_path", "")).lower()

    for dim in diff_dims:
        t_val = str(target_fact.get(dim, "UNK"))
        if t_val == "UNK":
            continue
        u_val = str(unit_fact.get(dim, "UNK"))
        src_map = unit_fact.get("source_unit_id") or {}
        is_direct_src = (src_map.get(dim) == unit_obj.get("unit_id"))

        if dim == "C":
            if t_val.lower() in low or is_direct_src:
                return True
        elif dim == "T":
            t_years = split_period_tags(t_val)
            if any(y in txt for y in t_years) or (u_val != "UNK" and (split_period_tags(u_val) & t_years) and is_direct_src):
                return True
        elif dim == "A":
            if u_val == t_val and (
                is_direct_src
                or any(k in low or k in sec for k in ["合并", "母公司", "consolidated", "parent company", "unconsolidated", "restated"])
            ):
                return True
        elif dim == "U":
            if u_val == t_val and (
                is_direct_src
                or t_val.lower() in low
                or any(k in low for k in ["单位", "人民币", "in millions", "in thousands", "in billions", "$"])
            ):
                return True
        elif dim == "S":
            if u_val == t_val or t_val.lower() in low or t_val.lower() in sec:
                return True
        elif dim == "M":
            if u_val == t_val:
                return True
    return False


def check_unit_satisfies_constraint(
    unit_obj: dict[str, Any],
    unit_fact: dict[str, Any],
    constraint: dict[str, Any],
) -> bool:
    """Table 5-3 a_ig in {0, 1}: whether unit i (with q_i=0) attests constraint g in G_q."""
    dim = constraint["dim"]
    val = str(constraint["val"])
    txt = str(unit_obj.get("text", ""))
    nosp = txt.replace(" ", "")

    if dim == "GRANULARITY" and val == "monthly_breakdown":
        # Requires genuine monthly table/series in unit text (e.g., at least 3 distinct months disclosed)
        months = set(re.findall(r"(?:1[0-2]|[1-9])月份?", nosp))
        return len(months) >= 3 or ("分月度" in nosp and "未披露" not in nosp)

    if dim == "DISCLOSURE_DETAIL":
        if val == "named_top5_counterparty":
            has_top5_ctx = any(k in nosp for k in ["供应商", "客户"])
            has_real_corp = any(k in nosp for k in ["有限公司", "股份公司", "集团", "Limited", "Inc.", "Corp"])
            is_anonymized = any(k in nosp for k in ["第一名", "供应商一", "供应商1", "客户一", "客户1", "单位一", "名次"])
            return has_top5_ctx and has_real_corp and not is_anonymized
        if val == "positive_cash_dividend_detail":
            if any(k in nosp for k in ["不派发现金红利", "不进行利润分配", "未实施现金分红", "无现金分红"]):
                return False
            return ("现金分红" in nosp or "派发现金" in nosp) and bool(re.search(r"\d+\.\d+", nosp))

    f_val = str(unit_fact.get(dim, "UNK"))
    if f_val == "UNK":
        if dim == "S" and val == "特定业务分部":
            return any(k in nosp for k in ["分部", "分产品", "分行业", "板块"])
        return False

    if dim == "T":
        return periods_overlap_or_match(f_val, val)
    if dim == "S" and val in ("特定业务分部", "segment"):
        return f_val not in ("UNK", "集团整体", "母公司本部", "group_consolidated")
    return f_val == val


def check_unit_satisfies_slot_role(
    unit_obj: dict[str, Any],
    unit_fact: dict[str, Any],
    slot_role: str,
) -> bool:
    """
    Table 5-2 & Table 5-3 b_ir in {0, 1}:
    Supports both standard roles ('value', 'unit', 'reason') and slot-indexed roles ('value(2024)', 'period(2025)').
    """
    roles = set(unit_fact.get("R") or [])
    m = re.match(r"^([a-z_]+)\(([^)]+)\)$", slot_role)
    if not m:
        if slot_role == "header" and unit_obj.get("unit_type") == "table_header":
            return True
        return slot_role in roles

    base_role, slot_arg = m.group(1), m.group(2)
    if base_role not in roles:
        return False
    # Check period or scope slot binding
    f_t = str(unit_fact.get("T", "UNK"))
    txt = str(unit_obj.get("text", ""))
    if re.match(r"^(199\d|20[0-2]\d)$", slot_arg):
        return periods_overlap_or_match(f_t, slot_arg) or (slot_arg in txt)
    f_s = str(unit_fact.get("S", "UNK"))
    return (slot_arg.lower() in f_s.lower()) or (slot_arg.lower() in txt.lower())

