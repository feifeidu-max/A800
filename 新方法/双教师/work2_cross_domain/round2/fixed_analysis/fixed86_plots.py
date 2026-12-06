"""固定86的五张图。仅由已验身份的分析入口调用；生成不等于视觉验收。

保留旧analysis布局类别：HM柱图、配对trial线图、逐类横柱图、GT流动堆叠图。
增加第四候选及三组后验pairs；LF1独立标签/斜线/虚线，不做视觉优胜暗示。
"""
from pathlib import Path
import hashlib
import warnings

MAIN = ("B2_ORTH", "LF0", "LF01", "LF1")
LABELS = ("B2_ORTH", "LF0\nOOF预选", "LF01", "LF1\n后验补证")
PAIRS = (("LF0", "B2_ORTH"), ("LF01", "LF0"), ("LF01", "B2_ORTH"),
         ("LF1", "LF0"), ("LF1", "LF01"), ("LF1", "B2_ORTH"))
SHOTS = (1, 5)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
FONT = "D:/WINDOWS/Fonts/simhei.ttf"
FLOW = ("correct", "within_group_wrong", "cross_group_wrong", "source_private")
FLOW_ZH = ("正确", "同组错", "跨组错", "源私有")
CLASS_ZH = ("桌", "窗", "柜", "门", "椅", "地板", "墙", "显示器", "白板", "办公椅", "瓶子", "门框", "键盘",
            "窗框", "鼠标", "纸", "百叶窗", "垃圾桶", "电话", "书", "搁板", "水槽", "窗台", "包", "烟雾探测器")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_glyphs(text, cmap):
    missing = sorted(c for c in set(text) if not c.isspace() and ord(c) not in cmap)
    need(not missing, "显式字体缺字符，拒绝乱码图：" + "".join(missing))


def figure_specs():
    """纯数据布局合同，用CPU测试验证覆盖，测试不渲染/不输出合成结果图。"""
    return [dict(stem="main_hm_support_trial_sd", candidates=list(MAIN), shots=list(SHOTS), posterior=["LF1"]),
            dict(stem="paired_hm_each_trial", pairs=[list(p) for p in PAIRS], shots=list(SHOTS), trials=[1, 2, 3, 4, 5], posterior_pairs=[list(p) for p in PAIRS[3:]])] + [
            dict(stem="class_iou_delta_k%d" % k, shot=k, pairs=[list(p) for p in PAIRS], evaluation_ids=list(range(25))) for k in SHOTS] + [
            dict(stem="gt_group_flow_percent", candidates=list(MAIN), shots=list(SHOTS), gt_groups=["base", "novel"], parts=list(FLOW))]


def render_plots(report, output, font_path):
    need(report.get("schema") == "fixed86_analysis_v1" and report.get("status") == "complete", "只能绘制完整固定86分析")
    path = Path(font_path).resolve()
    need(path == Path(FONT).resolve() and path.is_file(), "必须显式使用 " + FONT)
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ft2font
    from matplotlib.text import Text
    from matplotlib.patches import Patch
    font = font_manager.FontProperties(fname=str(path))
    font_info = dict(path=str(path), sha256=sha(path), family=font.get_name(), coverage_checked=True)
    cmap = ft2font.FT2Font(str(path)).get_charmap()
    require_glyphs("".join(CLASS_ZH) + "新固定数值版本后验补证预选负差支持试验样本标准差", cmap)
    output = Path(output)
    tables = report["audited_tables"]
    metrics = {(r["candidate"], r["shot"]): r for r in tables["primary_preregistered"] + tables["lf1_post_query"]}
    pairs = {(r["method"], r["baseline"], r["shot"]): r for r in tables["comparisons"]}
    classes = {(r["method"], r["baseline"], r["shot"], r["evaluation_id"]): r for r in tables["class_deltas"]}
    flows = {(r["candidate"], r["shot"], r["gt_group"]): r for r in tables["gt_group_flows"]}
    files = []

    def save(fig, stem):
        try:
            # Tick formatters materialize all Text objects before assigning the explicit font.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"Glyph .* missing from.*")
                fig.canvas.draw()
            for text in fig.findobj(match=Text):
                require_glyphs(text.get_text(), cmap)
                size = text.get_fontsize()
                text.set_fontproperties(font)
                text.set_fontsize(size)
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r"Glyph .* missing from.*")
                for extension in ("pdf", "svg", "png"):
                    file = output / (stem + "." + extension)
                    need(not file.exists(), "拒绝覆盖图件：" + file.name)
                    fig.savefig(file, dpi=200, bbox_inches="tight", metadata={"Creator": "build_fixed86_analysis.py"})
                    files.append(dict(file=file.name, bytes=file.stat().st_size, sha256=sha(file)))
        finally:
            plt.close(fig)

    with matplotlib.rc_context({"axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "path", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), constrained_layout=True)
        for ax, shot in zip(axes, SHOTS):
            rows = [metrics[(c, shot)]["metrics"]["hm"] for c in MAIN]
            bars = ax.bar(range(4), [r["across_trials"]["mean"] for r in rows],
                yerr=[r["across_trials"]["sample_std"] for r in rows], capsize=4, color=COLORS, edgecolor="#444444", linewidth=.6)
            bars[3].set_hatch("///")
            for i, row in enumerate(rows):
                ax.scatter([i + (j - 2) * .045 for j in range(5)], [r["seed_mean"] for r in row["trials"]], s=18, color="#333333", zorder=3)
            ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
            ax.set_ylabel("HM（%）"); ax.set_title("%d-shot" % shot)
            ax.axvline(2.5, color="#777777", linestyle="--", linewidth=.8)
            ax.axhline(0, color="#555555", linewidth=.6)
            ax.set_ylim(bottom=0)
        fig.suptitle("固定新数值版本 HM：均值与五支持试验样本标准差\nLF0保留OOF预选身份；斜线LF1为固定anchor=1后验补证")
        save(fig, "main_hm_support_trial_sd")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8.8), sharex=True, sharey="col", constrained_layout=True)
        for row_index, group in enumerate((PAIRS[:3], PAIRS[3:])):
            for col_index, shot in enumerate(SHOTS):
                ax = axes[row_index, col_index]
                for color, (a, b) in zip(COLORS[:3], group):
                    data = pairs[(a, b, shot)]["gain_pp"]["hm"]
                    ax.plot(range(1, 6), [r["seed_mean"] for r in data["trials"]], marker="o", color=color,
                            linestyle="--" if row_index else "-", label=a + " - " + b)
                ax.axhline(0, color="#555555", linestyle=":", linewidth=.8)
                ax.set_xticks(range(1, 6)); ax.set_xlabel("支持试验"); ax.set_ylabel("配对HM差（百分点）")
                ax.set_title("%d-shot %s" % (shot, "LF1后验比较" if row_index else "原预登记比较"))
                if row_index == 1 and shot == 5:
                    ax.legend(fontsize=9, loc="lower left")
                else:
                    ax.legend(fontsize=9)
        fig.suptitle("六固定配对：每trial先平均两个训练seed；全部负值保留")
        save(fig, "paired_hm_each_trial")

        for shot in SHOTS:
            fig, axes = plt.subplots(2, 3, figsize=(16, 18), sharey=True, constrained_layout=True)
            for index, ((a, b), ax) in enumerate(zip(PAIRS, axes.flat)):
                stats = [classes[(a, b, shot, i)]["iou_delta_pp"]["across_trials"] for i in range(25)]
                bars = ax.barh(range(25), [r["mean"] for r in stats], xerr=[r["sample_std"] for r in stats],
                    color=COLORS[index % 3], capsize=2, edgecolor="#444444", linewidth=.3)
                if index >= 3:
                    for bar in bars:
                        bar.set_hatch("///")
                ax.axvline(0, color="#555555", linewidth=.8)
                ax.axhline(6.5, color="#999999", linestyle=":", linewidth=.7)
                ax.set_yticks(range(25)); ax.set_yticklabels(CLASS_ZH)
                ax.set_title(a + " - " + b + ("（后验）" if index >= 3 else ""))
                ax.set_xlabel("IoU差（百分点）")
            axes[0, 0].invert_yaxis()
            fig.suptitle("%d-shot逐类差：均值与五支持试验样本标准差\n协议类别顺序、全部六比较；下排斜线为LF1后验补证" % shot)
            save(fig, "class_iou_delta_k%d" % shot)

        fig, axes = plt.subplots(2, 2, figsize=(12, 9.3), constrained_layout=True)
        fig.get_layout_engine().set(rect=(0, .055, 1, .945))
        flow_colors = ("#009E73", "#999999", "#E69F00", "#CC79A7")
        for row_index, shot in enumerate(SHOTS):
            for col_index, group in enumerate(("base", "novel")):
                ax = axes[row_index, col_index]
                rows = [flows[(c, shot, group)] for c in MAIN]
                if any(r["percent"][k]["across_trials"]["mean"] is None for r in rows for k in FLOW):
                    ax.text(.5, .5, "无有效GT，比例未定义", ha="center", va="center", transform=ax.transAxes)
                else:
                    bottom = [0.] * 4
                    for part, color in zip(FLOW, flow_colors):
                        heights = [r["percent"][part]["across_trials"]["mean"] for r in rows]
                        bars = ax.bar(range(4), heights, bottom=bottom, color=color, edgecolor="#555555", linewidth=.3)
                        bars[3].set_hatch("///")
                        bottom = [x + y for x, y in zip(bottom, heights)]
                ax.set_xticks(range(4)); ax.set_xticklabels(LABELS); ax.set_ylim(0, 100)
                ax.set_ylabel("GT组内比例（%）")
                ax.set_title("%d-shot %sGT：跨组错为%s" % (shot, "基类" if group == "base" else "新类", "base→novel" if group == "base" else "novel→base"))
        handles = [Patch(facecolor=color, label=label) for color, label in zip(flow_colors, FLOW_ZH)]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005), ncol=4, frameon=False)
        fig.suptitle("真实类别组内预测流动：四项互斥且守恒\nLF1斜线为后验补证；各项样本标准差见完整表")
        save(fig, "gt_group_flow_percent")
    need(sha(path) == font_info["sha256"], "绘图期间字体改变")
    need(len(files) == 15, "必须五图各三格式")
    return dict(generated=True, font=font_info, files=files, figures=figure_specs(),
        visual_acceptance="pending_real_data_review", visually_reviewed=False,
        error_bars="sample SD of five support-trial means; each mean averages two training seeds",
        posterior_encoding="LF1标签和柱斜线；LF1配对另行虚线；后验逐类图在下排")
