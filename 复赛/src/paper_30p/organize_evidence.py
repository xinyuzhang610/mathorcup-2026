"""Assemble the scientific appendices from the frozen revision and archived tables."""
import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
BASE = V4 / "paper_revision"
REF = V4 / "reference/v3"
original = (BASE / "appendix.md").read_text("utf8")
body = (BASE / "manuscript.md").read_text("utf8")


def block(source, heading):
    """Return content beneath the exact heading up to the next heading."""
    pattern = r"(?m)^#{2,4} " + re.escape(heading) + r"\n"
    start = re.search(pattern, source).end()
    end = re.search(r"(?m)^#{2,4} ", source[start:])
    return source[start:start + end.start()].strip() if end else source[start:].strip()


def line_group(text):
    return text.strip()


def write_appendix():
    a = [
        "@appendix\n## 附录 A 低醇风味诊断补充证据",
        "本附录支撑第 4 章。逐酒记录、跨研究验证、完整贡献分摊与辅助机理图分别供核对参照、可迁移性和工艺假设。",
        "### A.1 商业参照、字段映射与支持域",
        block(original, "A.1 选择哪些量作为证据").replace(
            "数据包同时保留 V2 各参照风格的家族同时上界，便于研究者按不同问题改变参照解释。",
            "数据包保存各全醇参照的家族同时上界。允许 21 种全醇风格自由混合时，酒体、余味和乙醛的差值范围及重抽包络均以各风格结果为依据。其用途是检验对参照构成的敏感性。"),
        "### A.2 全醇验证及跨研究端点",
        block(original, "A.2 端点之间的可解释程度"),
        "### A.3 化学贡献的完整分摊",
        block(original, "A.3 七个方向的拟合差值分摊"),
        "附图对应{{fig:f05_forest}}中的酒体和余味分摊，将两个端点分别放在两个极坐标面板。虚线环代表零值。估计点在环内为负，在环外为正。",
        "@fig forest_radial",
        "### A.4 描述性关联与辅助树模型",
        block(original, "A.4 化学与感官的补充图").replace(
            "两侧弦图和网络按 Spearman ρ 计算，不作因果推断。",
            "弦图和网络以 Spearman 秩相关描述样本中的关联。"),
        "花瓣图按口感、香气、基本味和缺陷分组。从内到外为乙醇、固形物、乙酯、高级醇、含硫物、苦度和酸度。三角矩阵报告模块间的秩相关，斜边至感官属性的连线仅绘 |ρ|≥0.20，青色为正，橙色为负。分组相关可能同时受风格与工艺影响。",
        "@fig petals",
        "@fig triangle",
        "辅助树模型预选 12 个代表字段，在主分区九个开发折分别拟合酒体和余味回归，在相应留出酒上计算 TreeSHAP。每个端点汇总三轮共 750 次留出评价，涉及 250 款不同酒。节点显示平均绝对 SHAP 值，边显示同一字段对两个对称交互格合计后的平均绝对值。两个端点共用图中刻度。方向和工艺效应仍依赖第 4 章的模型解释及后续受控实验。",
        "@fig shap_network",
    ]
    b = [
        "## 附录 B 风格分类与感官预测的完整验证",
        "本附录支撑{{sec:5.3}}、{{sec:5.4}}及{{sec:6.1}}至{{sec:6.3}}。先报告分类的逐类结果，再给出三种缺测机制的完整指标和竞争模型证据。",
        "### B.1 风格误判及逐类召回",
        block(original, "B.1 从哪个角度读宏 F1"),
        "PCA 在全样本的 225 维化学分位数上做标准化与中位补齐，用于描述化学空间。前两个成分仅解释部分变异，右侧载荷连线显示绝对值不低于 0.32 的秩相关。误判弦图取 70% 随机缺失的 18 条频繁误判路径，弦带宽度对应主分区重复留出次数，箭头指向预测类别。",
        "@fig pca",
        "@fig confusion_chord",
        "### B.2 缺测机制与历史对照",
        block(original, "B.2 同一场景怎样公平重跑").replace(
            "下表分开报告两种分区和全部缺测机制。",
            "下表分开报告两种分区和全部缺测机制。表中历史 Brier 使用当时的折内选择风险头，汇总默认校准风险请见{{table:default_performance}}。"),
        "历史同折表保留项目版本标识，V1 为早期岭、树及图变量方案，V2 为潜在后验和轻量监督度量方案，V3 对应秩空间恢复及本地折内选择方案。探索版名称沿用档案。",
        "@table generations",
        "### B.3 化学恢复消融与局部风格融合",
        block(original, "B.3 可观测化学与类别难度"),
        "@fig f10_geometry",
        block(original, "F.1 局部化学结构提供多少互补证据").replace("@fig v4_fusion","@fig v4_fusion\n@table v4_style_routes"),
        "### B.4 四十项感官输出的逐端点验证",
        "各端点按附件字段顺序排列。A 和 F 分别对应香气与风味，误差使用原平均分。边际覆盖和整酒联合覆盖衡量不同事件。{{sec:6.2}}给出八个端点的环状对照。",
        "#### B.4.1 随机缺失",
        block(original, "C.1 随机缺失"),
        "#### B.4.2 成组缺失",
        block(original, "C.2 成组缺失"),
        "#### B.4.3 低值优先缺失",
        block(original, "C.3 与低浓度相关的缺失"),
        "#### B.4.4 感官误差和离散程度",
        block(original, "C.4 感官误差形态"),
        "### B.5 竞争路线与任务共享",
        block(body, "6.1 预训练模型和缺失门控"),
        block(body, "6.3 任务共享与负迁移"),
    ]
    c = [
        "## 附录 C 风险预测、校准与联合不确定性",
        "本附录支撑{{sec:5.5}}、{{sec:5.6}}及{{sec:6.2}}。风险对应品评超阈事件，联合区间对应整酒四十项感官均分，两者分别校准。",
        "### C.1 风险阈值与分箱校准",
        block(original, "D.1 事件如何改变"),
        "@table risk",
        "分箱图左侧比较相同边际下的并集模型，右侧在每箱至少十条留出预测的条件下比较校准。附图比较折内概率路线与分箱结果。主分区的概率头若内选回到发生率，场景变化对预测的影响会消失。",
        "@fig f14_risk",
        "### C.2 五项状态的依赖概率",
        "结构化概率对照枚举五个二元端点的 32 种状态。相应化学字段、七个化学主成分和缺测标志进入各端点的对数几率。{{eq:ising}} 中 b 为二元状态、u(x) 为端点局部项、J 为共享两两交互、Zₓ 为对 32 个状态求和的归一常数。并集概率是 1 减全零状态概率。物质身份影响系数收缩。模型以 Fréchet 上下界和独立边际合成结果作核验。",
        "@eq ising",
        "共现网络的节点面积随实际超阈比率增加，线宽随二元 φ 相关绝对值增加。状态模型的依赖项对解释联合概率有用，留出误差的改善不稳定。",
        "@fig risk_network",
        "### C.3 面板重抽与软化监督",
        block(original, "F.2 从同酒面板重抽取得较平滑的监督").replace("@fig v4_risk","@fig v4_risk\n@table v4_risk_routes"),
        "### C.4 坐标边际与整酒联合命中的区分",
        "联合区间主结果见{{table:intervals}}。逐项校准的边际区间在 70% 随机缺失时，主分区只有 14.5% 的酒四十项同时命中。对称盒用标准化绝对偏差统一扩展，单上尾以零为下界。七原型并集允许多块联合区域，每块由开发残差的一个原型中心生成。七项决策集仅考核五个风险代理及酒体、余味的同时命中。不同集合的尺度和命中含义必须按实际成员规则核验。",
        "### C.5 收缩协方差与区域外包",
        block(original, "F.3 四十维风险几何的覆盖代价").replace("@table v4_routes","@table v4_region_routes"),
    ]
    d = [
        "## 附录 D 自适应检测与预算优化",
        "本附录支撑{{sec:6.4}}。按成功测量字段数核对各路径。针对真实设备的失败成本或成组共测，需另有成本与可靠性记录。",
        "### D.1 等预算路径、配对差和入选率",
        block(original, "D.2 选测策略的配对误差"),
        "固定预测器下的预算轨迹见{{fig:f12_budget}}。68 项时，{{fig:assays_ring}}展示全部 225 字段入选率，{{fig:field_rose}}单列频繁入选的 16 项。图示选择频率直接给出既定策略分配检测资源的结果。",
        "@fig f12_budget",
        "@fig assays_ring",
        "@fig field_rose",
        "### D.2 高斯混合信息积分",
        block(original, "F.4 测量的条件信息积分与实际收益").replace("真实模型下单步信息", "在有限混合工作模型下单步信息"),
        "### D.3 选测后随机丢失的复核口径",
        "按原选择掩码、每酒匹配的随机顺序丢弃字段，0% 节点逐路线和预算核对原试验。主分区 36,000 行，另分区 12,000 行，合计 48,000 行留出评价，汇总为 96 个实际计算网格点。两个分区各来自同一批 250 款酒。逐酒数据为 budget_stress_products.csv，网格数据为 budget_stress.csv。与正文{{fig:budget_stress}}一一对应。附录 F 的原计算程序保留掩码顺序、取整与指标定义。",
    ]
    e = [
        "## 附录 E 实验复现与计算核验",
        "### E.1 冻结分区与样本独立性",
        block(original, "E.1 分区身份与假设"),
        "风格、风险与区域比较共用相同外折及十个遮盖场景。同域另分区只检验划分敏感性。风险结果表中某些候选程序将三个阈值的行合在 n 中，1 分阈值的评价次数为相应计数的三分之一。模型拓展到独立厂线还需验证。参照第 3 章及{{sec:6.1}}。",
        "### E.2 数值复核、配对指标和证据索引",
        block(original, "E.2 数学数值核验和可否证结论"),
        "下表以酒款为重抽单位，保存冻结预测的差值区间。完整输入的后期融合、重缺失下的分类和感官、风险校准及区间宽度均保持其原有场景标签。",
        "@table paired",
        "低醇主结论可查 A 中的逐酒核验、分摊和外部端点表；缺测判别和感官退化可查 B 中的逐类与逐项结果；风险和区间结论可查 C 中的阈值、分箱与几何结果；测量结论可查 D 中的掩码、配对差和预算丢失结果。归档记录还从 200,000 行逐酒结果重算 240 行分组值，复核了 144 个预算位图，并在独立 Python 进程的代表折复算 16,800 行。上述为归档实验的复现记录。",
        "### E.3 默认原型、软件与复现顺序",
        block(original, "D.3 原型如何实际使用").replace(
            "V4 另附研究折权重及联合区域成员判定参数，预测表中的各维上下限是区域外包。",
            "探索性几何另附代表研究折权重和区域成员判定参数，其中预测表的各维上下限属于区域外包。"),
        "计算依赖及命令见附录 F。核心脚本包括 mechanism.py、experiment.py、calibration.py、research.py、measure_v4.py、diagnostics_v4.py。现有绘图采用公开 ModelViz 模板适配[17]。正文和附录保留经确认的图件。文档以组委会模板排版[18]。",
        "@code",
    ]
    (HERE / "appendix.md").write_text("\n\n".join(map(line_group, a+b+c+d+e))+"\n", "utf8")


def load_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def get_rows(rows, partition, **filters):
    return {float(row["rate"]):row for row in rows if row["partition"]==partition
            and row["mechanism"]=="mcar" and all(row[key]==value for key,value in filters.items())}


def write_tables():
    tables = json.loads((BASE/"tables.json").read_text("utf-8"))
    tables["generations"]["title"] = "历史基线与折内主路线的同折结果"
    source = tables.pop("v4_routes")
    specifications = [
        ("v4_style_routes", "风格融合与原分类头的留出比较", 0, 3, "指标为各分区的风格宏 F1。"),
        ("v4_risk_routes", "面板软化路线与原校准风险的留出比较", 3, 5, "指标为 1 分阈值代理事件的 Brier。"),
        ("v4_region_routes", "四十维尺度盒、椭球和交集的留出比较", 5, 8, "各格依次为实际联合命中率和平均外包宽度（分）。"),
    ]
    for key,title,start,end,note in specifications:
        tables[key] = dict(source, title=title, rows=source["rows"][start:end], note=note)
    rows=[]
    generations=load_rows(REF/"generations.csv")
    risk=load_rows(REF/"calibrated_metrics.csv")
    intervals=load_rows(REF/"candidate_metrics.csv")
    for partition, label in (("paired","主分区"),("alternate","另分区")):
        s=get_rows(generations,partition,name="V3")
        r=get_rows(risk,partition,route="calibrated_pool",threshold="1.0")
        i=get_rows(intervals,partition,task="interval",route="tolerance_upper")
        assert set(s)==set(r)==set(i)=={0.,.3,.5,.7}
        for rate in sorted(s):
            rows.append([label,f"{rate:.0%}",f"{float(s[rate]['f1']):.4f}",f"{float(s[rate]['mae']):.4f}",
                         f"{float(r[rate]['brier']):.4f}",f"{float(i[rate]['region']):.1%}",f"{float(i[rate]['width']):.3f}"])
    tables["default_performance"] = {
        "title":"默认路线在四档随机缺测下的留出性能",
        "head":["分区","新增缺失","宏 F1","感官 MAE","代理 Brier","联合命中","平均宽度"],
        "rows":rows, "widths":[2.1,2.1,2.0,2.2,2.3,2.3,2.4],
        "note":"风格和感官取折内选择路线，风险取 1 分阈值独立校准组合，区间取容许上界。MAE 与宽度单位为分。每档主分区 750 次、另分区 250 次留出评价，两者共用同一队列的 250 款酒。",
    }
    (HERE/"tables.json").write_text(json.dumps(tables,ensure_ascii=False,indent=2)+"\n","utf8")


if __name__ == "__main__":
    write_appendix()
    write_tables()
