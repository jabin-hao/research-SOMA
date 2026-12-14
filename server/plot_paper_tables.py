"""Generate LaTeX-booktabs-style academic table figures for SOMA reproduction and group meeting slides."""
import argparse
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ==============================================================================
# Reproduction metrics:
#   - SEN1-2 deterministic re-test (N=818, seed=2025, num_workers=0) from retest_table1_protocol.log
#   - Zero-shot WHU-SEN-City (N=277) & OSdataset (N=424) from Stage 1 / Stage 2 test logs
# Update values below and re-run `python server/plot_paper_tables.py` anytime.
# ==============================================================================
REPRO_DATA = {
    "sen12_ep38_whole": {
        "label": "SOMA (Ep.38, Whole)",
        "cmr": [78.97, 99.27, 99.88, 100.00, 100.00],  # ±20°, ±50px, s=1.0
        "r_avg": 0.85,  # 0.8527 px
    },
    "sen12_ep38_valid": {
        "label": r"SOMA (Ep.38, Valid$^\dagger$)",
        "cmr": [83.13, 99.27, 99.88, 100.00, 100.00],  # border-masked interior (88.6% area)
        "r_avg": 0.81,  # 0.8079 px
    },
    "sen12_ft_whole": {
        "label": "SOMA (+bf16 FT, Whole)",
        "cmr": [75.06, 99.51, 99.88, 100.00, 100.00],  # ±20°, ±50px, s=1.0
        "r_avg": 0.88,  # 0.8797 px
    },
    "sen12_ft_valid": {
        "label": r"SOMA (+bf16 FT, Valid$^\dagger$)",
        "cmr": [76.77, 99.39, 99.88, 100.00, 100.00],
        "r_avg": 0.86,  # 0.8614 px
    },
    "whu_ep38": {
        "label": "Ours (Ep.38)",
        "cmr5": 96.03,
        "cmr3": 86.64,
        "cmr2": 64.26,
        "cmr1": 11.91,
        "r_avg_lt5": 1.80,  # 1.8027 px
        "r_avg_all": 2.09,  # 2.0909 px
    },
    "whu_ft": {
        "label": "Ours (+bf16 FT)",
        "cmr5": 96.39,
        "cmr3": 92.06,
        "cmr2": 85.92,
        "cmr1": 49.82,
        "r_avg_lt5": 1.21,  # 1.2095 px
        "r_avg_all": 1.61,  # 1.6063 px
    },
    "os_ep38": {
        "label": "Ours (Ep.38)",
        "cmr5": 98.58,
        "cmr3": 90.80,
        "cmr2": 59.67,
        "cmr1": 3.54,
        "r_avg_lt5": 1.95,  # 1.9539 px
        "r_avg_all": 2.02,  # 2.0172 px
    },
    "os_ft": {
        "label": "Ours (+bf16 FT)",
        "cmr5": 99.29,
        "cmr3": 98.11,
        "cmr2": 83.02,
        "cmr1": 12.74,
        "r_avg_lt5": 1.53,  # 1.5252 px
        "r_avg_all": 1.66,  # 1.6579 px
    },
}

SEN12_BASELINES = [
    ("MI", "(Suri and Reinartz 2009)", [44.03, 53.45, 57.16, 58.78, 60.01]),
    ("CFOG", "(Ye et al. 2019)", [46.02, 59.73, 64.87, 66.58, 67.53]),
    ("DDFN", "(Zhang et al. 2020)", [49.64, 65.63, 72.76, 74.95, 76.00]),
    ("FFT U-Net", "(Fang et al. 2021)", [54.87, 73.43, 79.90, 83.52, 86.56]),
    ("MoPSI", "(Liu et al. 2023)", [60.87, 81.71, 90.18, 92.27, 93.60]),
    ("OSMNet", "(Zhang et al. 2021)", [62.58, 83.04, 91.13, 93.13, 94.46]),
    ("RMSO-ConvNeXt", "(Yang et al. 2025)", [68.67, 86.18, 92.46, 94.46, 95.60]),
    ("SO-ConvNeXt", "(Yang et al. 2025)", [74.38, 90.27, 94.36, 95.70, 96.27]),
]

SEN12_PAPER = {
    "label": "SOMA (Paper)",
    "cmr": [86.67, 94.50, 95.97, 97.56, 98.78],
    "r_avg": 0.94,  # Table 3 SOMA (full) R_avg
}

GEN_PAPER = {
    "WHU-SEN-City": {"res": "10m", "src": "Sentinel-1\nSentinel-2", "cmr5": 96.75, "r_avg": 1.80},
    "OSdataset": {"res": "1m", "src": "Google Earth\nGaoFen-3", "cmr5": 92.96, "r_avg": 3.37},
}

# Verified multi-protocol deterministic re-evaluation on SEN1-2 (N=818, seed=2025, num_workers=0)
PROTOCOL_RETEST = [
    {
        "title": "Table 1 (No Scale)",
        "spec": r"$\pm 5^\circ,\ \pm 32\mathrm{px},\ s=1.0$",
        "area": "93.6%",
        "rows": [
            {"stage": "Ep.38", "w_avg": 0.8756, "w_c1": 73.84, "w_c5": 100.00, "v_avg": 0.8580, "v_c1": 75.06, "v_c5": 100.00},
            {"stage": "+bf16 FT", "w_avg": 0.9396, "w_c1": 66.01, "w_c5": 100.00, "v_avg": 0.9307, "v_c1": 66.87, "v_c5": 100.00},
        ],
    },
    {
        "title": "Upstream Ablation",
        "spec": r"$\pm 20^\circ,\ \pm 50\mathrm{px},\ s=1.0$",
        "area": "88.6%",
        "rows": [
            {"stage": "Ep.38", "w_avg": 0.8527, "w_c1": 78.97, "w_c5": 100.00, "v_avg": 0.8079, "v_c1": 83.13, "v_c5": 100.00, "highlight": True},
            {"stage": "+bf16 FT", "w_avg": 0.8797, "w_c1": 75.06, "w_c5": 100.00, "v_avg": 0.8614, "v_c1": 76.77, "v_c5": 100.00},
        ],
    },
    {
        "title": "Paper Text + Scale",
        "spec": r"$\pm 5^\circ,\ \pm 32\mathrm{px},\ s\in[0.8,1.2]$",
        "area": "89.2%",
        "rows": [
            {"stage": "Ep.38", "w_avg": 28.5782, "w_c1": 0.86, "w_c5": 8.68, "v_avg": 28.0243, "v_c1": 0.86, "v_c5": 8.44},
            {"stage": "+bf16 FT", "w_avg": 28.3820, "w_c1": 0.73, "w_c5": 8.80, "v_avg": 27.8209, "v_c1": 0.73, "v_c5": 8.56},
        ],
    },
]


def _configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "none",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


def _fmt_delta(val):
    if abs(val) < 0.005:
        return "(0.00)"
    return f"({val:+.2f})"


def _rank_columns(rows_values, higher_is_better):
    """Return per-column (best_row_indices, second_row_indices) among non-None floats."""
    n_cols = len(higher_is_better)
    ranks = []
    for c in range(n_cols):
        vals = [(r, v[c]) for r, v in enumerate(rows_values) if v[c] is not None]
        if not vals:
            ranks.append((set(), set()))
            continue
        sorted_unique = sorted({v for _, v in vals}, reverse=higher_is_better[c])
        best_val = sorted_unique[0]
        second_val = sorted_unique[1] if len(sorted_unique) > 1 else None
        best_rows = {r for r, v in vals if abs(v - best_val) < 1e-9}
        second_rows = {r for r, v in vals if second_val is not None and abs(v - second_val) < 1e-9}
        ranks.append((best_rows, second_rows))
    return ranks


def _underline_text_objects(fig, ax, text_items, y_offset=0.075):
    """Draw exact-width horizontal underlines beneath flagged Text objects."""
    if not text_items:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for txt in text_items:
        bbox = txt.get_window_extent(renderer=renderer)
        (x0, y0) = inv.transform((bbox.x0, bbox.y0))
        (x1, _) = inv.transform((bbox.x1, bbox.y0))
        pad = 0.0025
        y_line = y0 - y_offset
        ax.plot([x0 - pad, x1 + pad], [y_line, y_line], color="#111111", lw=0.75, solid_capstyle="butt")


def _init_table_ax(ax, total_height):
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, total_height)
    ax.axis("off")


def _draw_rule(ax, y, x0=0.015, x1=0.985, lw=0.8):
    ax.plot([x0, x1], [y, y], color="#111111", lw=lw, solid_capstyle="butt")


def draw_table1_sen12(fig, ax, compact=False):
    """Render Table 1 style SEN1-2 comparison (Paper, +bf16 FT, Ep.38 Whole & Valid)."""
    ft_w = REPRO_DATA["sen12_ft_whole"]
    ep38_w = REPRO_DATA["sen12_ep38_whole"]
    ep38_v = REPRO_DATA["sen12_ep38_valid"]

    x_method = 0.022
    x_cols = [0.435, 0.535, 0.635, 0.735, 0.835, 0.940]
    headers = ["1px", "2px", "3px", "4px", "5px"]
    fs_head = 9.5 if compact else 10.0
    fs_body = 9.0 if compact else 9.4
    fs_cite = 8.3 if compact else 8.7
    fs_note = 7.4 if compact else 7.9

    header_h = 1.98
    baseline_h = 1.38
    soma_h = 0.88
    delta_h = 0.80
    foot_h = 1.32
    total_h = header_h + len(SEN12_BASELINES) * baseline_h + 4 * soma_h + delta_h + foot_h + 0.30

    _init_table_ax(ax, total_h)

    y = total_h - 0.14
    _draw_rule(ax, y, lw=1.55)

    y_g = y - 0.48
    ax.text(x_method, y_g, "Method", ha="left", va="center", fontsize=fs_head, fontweight="bold")
    cmr_center = 0.5 * (x_cols[0] + x_cols[4])
    ax.text(cmr_center, y_g, r"CMR@Threshold (%) $\uparrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_cols[5], y_g - 0.12, r"$\mathbf{R}_{\mathit{avg}}\;\downarrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")

    y_cmid = y - 0.92
    _draw_rule(ax, y_cmid, x0=x_cols[0] - 0.044, x1=x_cols[4] + 0.044, lw=0.75)

    y_sub = y - 1.34
    for idx, label in enumerate(headers):
        ax.text(x_cols[idx], y_sub, label, ha="center", va="center", fontsize=fs_head - 0.2)

    y_mid_top = y - 1.76
    _draw_rule(ax, y_mid_top, lw=0.85)

    numeric_rows = []
    for _, _, cmr in SEN12_BASELINES:
        numeric_rows.append(list(cmr) + [None])
    numeric_rows.append(list(SEN12_PAPER["cmr"]) + [SEN12_PAPER["r_avg"]])
    numeric_rows.append(list(ft_w["cmr"]) + [ft_w["r_avg"]])
    numeric_rows.append(list(ep38_w["cmr"]) + [ep38_w["r_avg"]])
    numeric_rows.append(list(ep38_v["cmr"]) + [ep38_v["r_avg"]])
    ranks = _rank_columns(numeric_rows, [True, True, True, True, True, False])

    underline_targets = []
    cur_y = y_mid_top

    for row_idx, (name, cite, cmr) in enumerate(SEN12_BASELINES):
        y_top_row = cur_y - 0.39
        y_bot_row = cur_y - 0.98
        y_num = 0.5 * (y_top_row + y_bot_row) + 0.05
        ax.text(x_method, y_top_row, name, ha="left", va="center", fontsize=fs_body)
        ax.text(x_method, y_bot_row, cite, ha="left", va="center", fontsize=fs_cite, color="#222222")

        vals = list(cmr) + [None]
        for c, val in enumerate(vals):
            txt_str = "—" if val is None else f"{val:.2f}"
            best_r, sec_r = ranks[c]
            fw = "bold" if row_idx in best_r else "normal"
            t_obj = ax.text(x_cols[c], y_num, txt_str, ha="center", va="center", fontsize=fs_body, fontweight=fw)
            if row_idx in sec_r:
                underline_targets.append(t_obj)
        cur_y -= baseline_h

    cur_y -= 0.06
    _draw_rule(ax, cur_y, lw=0.80)

    n_base = len(SEN12_BASELINES)
    soma_entries = [
        (n_base, SEN12_PAPER["label"], SEN12_PAPER["cmr"], f"{SEN12_PAPER['r_avg']:.2f}*", False),
        (n_base + 1, ft_w["label"], ft_w["cmr"], f"{ft_w['r_avg']:.2f}", False),
        (n_base + 2, ep38_w["label"], ep38_w["cmr"], f"{ep38_w['r_avg']:.2f}", False),
        (n_base + 3, ep38_v["label"], ep38_v["cmr"], f"{ep38_v['r_avg']:.2f}", True),
    ]
    for row_idx, label, cmr, r_str, is_highlight_row in soma_entries:
        y_row = cur_y - 0.45
        ax.text(
            x_method,
            y_row,
            label,
            ha="left",
            va="center",
            fontsize=fs_body,
            fontweight="bold" if is_highlight_row else "normal",
        )
        for c in range(6):
            txt_str = f"{cmr[c]:.2f}" if c < 5 else r_str
            best_r, sec_r = ranks[c]
            fw = "bold" if row_idx in best_r else "normal"
            t_obj = ax.text(x_cols[c], y_row, txt_str, ha="center", va="center", fontsize=fs_body, fontweight=fw)
            if row_idx in sec_r:
                underline_targets.append(t_obj)
        cur_y -= soma_h

    # Gray shaded delta row (Ep.38 Valid vs. Paper)
    delta_top = cur_y - 0.02
    delta_bot = delta_top - delta_h
    rect = Rectangle((0.015, delta_bot), 0.97, delta_h, facecolor="#E1E1E1", edgecolor="none", zorder=0)
    ax.add_patch(rect)
    y_delta = 0.5 * (delta_top + delta_bot)
    ax.text(
        x_method,
        y_delta,
        r"Ep.38 (Valid$^\dagger$) vs. Paper",
        ha="left",
        va="center",
        fontsize=fs_cite,
        style="italic",
        color="#222222",
    )
    deltas = [ep38_v["cmr"][i] - SEN12_PAPER["cmr"][i] for i in range(5)] + [ep38_v["r_avg"] - SEN12_PAPER["r_avg"]]
    for c, dval in enumerate(deltas):
        ax.text(x_cols[c], y_delta, _fmt_delta(dval), ha="center", va="center", fontsize=fs_cite, style="italic", color="#111111")

    y_bot_rule = delta_bot - 0.06
    _draw_rule(ax, y_bot_rule, lw=1.55)

    ax.text(
        0.018,
        y_bot_rule - 0.50,
        r"*Paper $R_{\mathrm{avg}}$ from Table 3 (SOMA full); Ours evaluated under $\pm 20^\circ/\pm 50\mathrm{px}, s=1.0$ ($N=818$, seed=2025).",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )
    ax.text(
        0.018,
        y_bot_rule - 0.96,
        r"$^\dagger$Valid excludes zero-padded rotation borders (88.6% area); whole-image $R_{\mathrm{avg}}$ is 0.85 (Ep.38) / 0.88 (+bf16 FT).",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )

    _underline_text_objects(fig, ax, underline_targets)


def draw_table2_generalization(fig, ax, compact=False):
    """Render Table 4 style zero-shot cross-dataset generalization comparison."""
    whu_ep38 = REPRO_DATA["whu_ep38"]
    whu_ft = REPRO_DATA["whu_ft"]
    os_ep38 = REPRO_DATA["os_ep38"]
    os_ft = REPRO_DATA["os_ft"]

    x_ds = 0.022
    x_res = 0.242
    x_src = 0.372
    x_setup = 0.575
    x_cmr5 = 0.775
    x_ravg = 0.925
    fs_head = 9.2 if compact else 9.8
    fs_body = 8.8 if compact else 9.4
    fs_small = 8.1 if compact else 8.6
    fs_note = 7.4 if compact else 8.0

    header_h = 1.10
    block_h = 3.25
    foot_h = 0.98
    total_h = header_h + 2 * block_h + foot_h + 0.24

    _init_table_ax(ax, total_h)

    y = total_h - 0.14
    _draw_rule(ax, y, lw=1.55)

    y_h = y - 0.50
    ax.text(x_ds, y_h, "Dataset", ha="left", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_res, y_h, "Res.", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_src, y_h, "Source", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_setup, y_h, "Method", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_cmr5, y_h, r"CMR@5px (%) $\uparrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_ravg, y_h, r"$\mathbf{R}_{\mathit{avg}}\;\downarrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")

    y_mid = y - 0.98
    _draw_rule(ax, y_mid, lw=0.85)

    blocks = [
        ("WHU-SEN-City", GEN_PAPER["WHU-SEN-City"], whu_ep38, whu_ft),
        ("OSdataset", GEN_PAPER["OSdataset"], os_ep38, os_ft),
    ]

    underline_targets = []
    cur_y = y_mid

    for b_idx, (ds_name, p_info, ep38_d, ft_d) in enumerate(blocks):
        y_r1 = cur_y - 0.46
        y_r2 = cur_y - 1.15
        y_r3 = cur_y - 1.84
        y_meta = y_r2

        ax.text(x_ds, y_meta, ds_name, ha="left", va="center", fontsize=fs_body, fontweight="bold")
        ax.text(x_res, y_meta, p_info["res"], ha="center", va="center", fontsize=fs_body)
        ax.text(x_src, y_meta, p_info["src"], ha="center", va="center", fontsize=fs_small, linespacing=1.25)

        ranks = _rank_columns(
            [
                [p_info["cmr5"], p_info["r_avg"]],
                [ep38_d["cmr5"], ep38_d["r_avg_lt5"]],
                [ft_d["cmr5"], ft_d["r_avg_lt5"]],
            ],
            [True, False],
        )

        row_specs = [
            (0, y_r1, "Paper", False, f"{p_info['cmr5']:.2f}", f"{p_info['r_avg']:.2f}"),
            (1, y_r2, ep38_d["label"], False, f"{ep38_d['cmr5']:.2f}", f"{ep38_d['r_avg_lt5']:.2f}*"),
            (2, y_r3, ft_d["label"], True, f"{ft_d['cmr5']:.2f}", f"{ft_d['r_avg_lt5']:.2f}*"),
        ]
        for r_i, y_r, setup_txt, bold_label, c_str, r_str in row_specs:
            ax.text(x_setup, y_r, setup_txt, ha="center", va="center", fontsize=fs_body, fontweight="bold" if bold_label else "normal")
            for col_idx, (x_pos, txt_str) in enumerate([(x_cmr5, c_str), (x_ravg, r_str)]):
                best_r, sec_r = ranks[col_idx]
                fw = "bold" if r_i in best_r else "normal"
                t_obj = ax.text(x_pos, y_r, txt_str, ha="center", va="center", fontsize=fs_body, fontweight=fw)
                if r_i in sec_r:
                    underline_targets.append(t_obj)

        d_top = y_r3 - 0.35
        d_bot = d_top - 0.70
        rect = Rectangle((x_setup - 0.105, d_bot), 0.985 - (x_setup - 0.105), 0.70, facecolor="#E1E1E1", edgecolor="none", zorder=0)
        ax.add_patch(rect)
        y_d = 0.5 * (d_top + d_bot)
        ax.text(x_setup, y_d, "+bf16 vs. Paper", ha="center", va="center", fontsize=fs_small, style="italic", color="#222222")
        ax.text(x_cmr5, y_d, _fmt_delta(ft_d["cmr5"] - p_info["cmr5"]), ha="center", va="center", fontsize=fs_small, style="italic")
        ax.text(x_ravg, y_d, _fmt_delta(ft_d["r_avg_lt5"] - p_info["r_avg"]), ha="center", va="center", fontsize=fs_small, style="italic")

        cur_y = d_bot - 0.08
        if b_idx == 0:
            _draw_rule(ax, cur_y + 0.02, lw=0.65)

    y_bot_rule = cur_y + 0.02
    _draw_rule(ax, y_bot_rule, lw=1.55)
    ax.text(
        0.018,
        y_bot_rule - 0.32,
        rf"*Pairs <5px RMSE (full-set: {whu_ft['r_avg_all']:.2f} WHU / {os_ft['r_avg_all']:.2f} OS); +bf16 leaps: "
        rf"WHU 1px {whu_ep38['cmr1']:.2f}$\rightarrow${whu_ft['cmr1']:.2f}%, OS 3px {os_ep38['cmr3']:.2f}$\rightarrow${os_ft['cmr3']:.2f}%.",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )
    ax.text(
        0.018,
        y_bot_rule - 0.68,
        r"Table 1 re-test ($\pm 5^\circ/\pm 32\mathrm{px}, s=1.0$): WHU 96.39% (1.25px <5px), OS 98.82% (1.69px <5px).",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )

    _underline_text_objects(fig, ax, underline_targets)


def draw_table3_soma_vs_crft(fig, ax, compact=False):
    """Render unified 512x512 cross-method comparison: CRFT-512 vs SOMA."""
    sen_ft = REPRO_DATA["sen12_ft_whole"]
    sen_ep38_v = REPRO_DATA["sen12_ep38_valid"]
    os_ft = REPRO_DATA["os_ft"]

    x_method = 0.022
    x_ds = 0.420
    x_res = 0.590
    x_err = 0.715
    x_cmr3 = 0.840
    x_cmr1 = 0.945

    fs_head = 9.1 if compact else 9.8
    fs_body = 8.7 if compact else 9.3
    fs_note = 7.4 if compact else 8.0

    header_h = 1.60
    row_h = 0.84
    foot_h = 1.00
    total_h = header_h + 5 * row_h + foot_h + 0.36

    _init_table_ax(ax, total_h)

    y = total_h - 0.14
    _draw_rule(ax, y, lw=1.55)

    y_g = y - 0.44
    ax.text(x_method, y_g, "Method", ha="left", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_ds, y_g, "Dataset (Setting)", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_res, y_g, "Res.", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_err, y_g, r"Error $\downarrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(0.5 * (x_cmr3 + x_cmr1), y_g, r"CMR (%) $\uparrow$", ha="center", va="center", fontsize=fs_head, fontweight="bold")

    y_cmid = y - 0.80
    _draw_rule(ax, y_cmid, x0=x_cmr3 - 0.048, x1=x_cmr1 + 0.042, lw=0.75)

    y_sub = y - 1.14
    ax.text(x_cmr3, y_sub, "3px", ha="center", va="center", fontsize=fs_head - 0.2)
    ax.text(x_cmr1, y_sub, "1px", ha="center", va="center", fontsize=fs_head - 0.2)

    y_mid = y - 1.46
    _draw_rule(ax, y_mid, lw=0.85)

    rows = [
        ("CRFT-512 (Official Best)", "OSdataset (In-Domain)", "512", 1.06, "AEPE", 93.23, 64.09),
        ("CRFT-512 (Official Best)", "RoadScene (In-Domain)", "512", 1.58, "AEPE", 85.82, 46.46),
        ("SOMA (+bf16 FT)", "OSdataset (Zero-Shot)", "512", os_ft["r_avg_all"], "RMSE", os_ft["cmr3"], os_ft["cmr1"]),
        ("SOMA (+bf16 FT, Whole)", "SEN1-2 (In-Domain)", "512", sen_ft["r_avg"], "RMSE", sen_ft["cmr"][2], sen_ft["cmr"][0]),
        (sen_ep38_v["label"], "SEN1-2 (In-Domain)", "512", sen_ep38_v["r_avg"], "RMSE", sen_ep38_v["cmr"][2], sen_ep38_v["cmr"][0]),
    ]
    ranks = _rank_columns([[r[3], r[5], r[6]] for r in rows], [False, True, True])

    underline_targets = []
    cur_y = y_mid
    for idx, (m_name, ds_lbl, res_lbl, err_v, err_kind, cmr3, cmr1) in enumerate(rows):
        if idx == 2:
            cur_y -= 0.08
            _draw_rule(ax, cur_y, lw=0.75)
        y_r = cur_y - 0.44
        is_best_soma = idx == 4

        if is_best_soma:
            rect = Rectangle((0.015, y_r - 0.37), 0.97, 0.74, facecolor="#EAEAEA", edgecolor="none", zorder=0)
            ax.add_patch(rect)

        ax.text(x_method, y_r, m_name, ha="left", va="center", fontsize=fs_body, fontweight="bold" if is_best_soma else "normal")
        ax.text(x_ds, y_r, ds_lbl, ha="center", va="center", fontsize=fs_body)
        ax.text(x_res, y_r, res_lbl, ha="center", va="center", fontsize=fs_body)

        col_specs = [
            (0, x_err, f"{err_v:.2f} ({err_kind})"),
            (1, x_cmr3, f"{cmr3:.2f}"),
            (2, x_cmr1, f"{cmr1:.2f}"),
        ]
        for c_i, x_pos, txt_str in col_specs:
            best_r, sec_r = ranks[c_i]
            fw = "bold" if idx in best_r else "normal"
            t_obj = ax.text(x_pos, y_r, txt_str, ha="center", va="center", fontsize=fs_body, fontweight=fw)
            if idx in sec_r:
                underline_targets.append(t_obj)

        cur_y -= row_h

    y_bot_rule = cur_y - 0.05
    _draw_rule(ax, y_bot_rule, lw=1.55)
    ax.text(
        0.018,
        y_bot_rule - 0.32,
        "Note: CRFT-512 evaluates at 512x512 after 1500/100+ epochs in-domain training; zero-shot SOMA reaches 98.11% @3px on OSdataset.",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )
    ax.text(
        0.018,
        y_bot_rule - 0.68,
        r"$^\dagger$Valid excludes zero-padded rotation borders (88.6% area); whole-image Ep.38 SEN1-2 is 0.85 RMSE / 78.97% @1px.",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )

    _underline_text_objects(fig, ax, underline_targets)


def draw_table4_protocol_retest(fig, ax, compact=False):
    """Render SEN1-2 multi-protocol & valid-mask diagnostic table."""
    x_proto = 0.020
    x_area = 0.278
    x_stage = 0.378
    x_w = [0.495, 0.580, 0.665]  # R_avg, @1px, @5px (Whole)
    x_v = [0.768, 0.856, 0.944]  # R_avg, @1px, @5px (Valid)

    fs_head = 9.0 if compact else 9.6
    fs_body = 8.6 if compact else 9.2
    fs_small = 7.9 if compact else 8.4
    fs_note = 7.4 if compact else 8.0

    header_h = 1.62
    block_h = 1.78
    foot_h = 1.00
    total_h = header_h + len(PROTOCOL_RETEST) * block_h + foot_h + 0.26

    _init_table_ax(ax, total_h)

    y = total_h - 0.14
    _draw_rule(ax, y, lw=1.55)

    y_g = y - 0.44
    ax.text(x_proto, y_g, "Protocol", ha="left", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_area, y_g, "Valid Area", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_stage, y_g, "Stage", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_w[1], y_g, "Whole Image", ha="center", va="center", fontsize=fs_head, fontweight="bold")
    ax.text(x_v[1], y_g, "Valid Mask (No Border)", ha="center", va="center", fontsize=fs_head, fontweight="bold")

    y_cmid = y - 0.80
    _draw_rule(ax, y_cmid, x0=x_w[0] - 0.042, x1=x_w[2] + 0.042, lw=0.75)
    _draw_rule(ax, y_cmid, x0=x_v[0] - 0.042, x1=x_v[2] + 0.042, lw=0.75)

    y_sub = y - 1.14
    sub_labels = [r"$R_{\mathit{avg}}\downarrow$", r"@1px$\uparrow$", r"@5px$\uparrow$"]
    for idx, lbl in enumerate(sub_labels):
        ax.text(x_w[idx], y_sub, lbl, ha="center", va="center", fontsize=fs_head - 0.2)
        ax.text(x_v[idx], y_sub, lbl, ha="center", va="center", fontsize=fs_head - 0.2)

    y_mid = y - 1.48
    _draw_rule(ax, y_mid, lw=0.85)

    flat_rows = []
    for blk in PROTOCOL_RETEST:
        for row in blk["rows"]:
            flat_rows.append([row["w_avg"], row["w_c1"], row["w_c5"], row["v_avg"], row["v_c1"], row["v_c5"]])
    ranks = _rank_columns(flat_rows, [False, True, True, False, True, True])

    underline_targets = []
    cur_y = y_mid
    flat_idx = 0

    for b_idx, blk in enumerate(PROTOCOL_RETEST):
        y_r1 = cur_y - 0.46
        y_r2 = cur_y - 1.18
        y_meta = 0.5 * (y_r1 + y_r2)

        ax.text(x_proto, y_meta + 0.24, blk["title"], ha="left", va="center", fontsize=fs_body, fontweight="bold")
        ax.text(x_proto, y_meta - 0.24, blk["spec"], ha="left", va="center", fontsize=fs_small, color="#333333")
        ax.text(x_area, y_meta, blk["area"], ha="center", va="center", fontsize=fs_body)

        for r_offset, row in enumerate(blk["rows"]):
            y_r = y_r1 if r_offset == 0 else y_r2
            is_hi = row.get("highlight", False)
            if is_hi:
                rect = Rectangle((x_stage - 0.055, y_r - 0.34), 0.985 - (x_stage - 0.055), 0.68, facecolor="#EAEAEA", edgecolor="none", zorder=0)
                ax.add_patch(rect)

            ax.text(x_stage, y_r, row["stage"], ha="center", va="center", fontsize=fs_body, fontweight="bold" if is_hi else "normal")

            col_vals = [
                (x_w[0], f"{row['w_avg']:.2f}" if row["w_avg"] >= 10 else f"{row['w_avg']:.4f}"),
                (x_w[1], f"{row['w_c1']:.2f}"),
                (x_w[2], f"{row['w_c5']:.2f}"),
                (x_v[0], f"{row['v_avg']:.2f}" if row["v_avg"] >= 10 else f"{row['v_avg']:.4f}"),
                (x_v[1], f"{row['v_c1']:.2f}"),
                (x_v[2], f"{row['v_c5']:.2f}"),
            ]
            for c_i, (x_pos, txt_str) in enumerate(col_vals):
                best_r, sec_r = ranks[c_i]
                fw = "bold" if flat_idx in best_r else "normal"
                t_obj = ax.text(x_pos, y_r, txt_str, ha="center", va="center", fontsize=fs_body, fontweight=fw)
                if flat_idx in sec_r:
                    underline_targets.append(t_obj)
            flat_idx += 1

        cur_y -= block_h
        if b_idx < len(PROTOCOL_RETEST) - 1:
            _draw_rule(ax, cur_y + 0.06, lw=0.65)

    y_bot_rule = cur_y + 0.04
    _draw_rule(ax, y_bot_rule, lw=1.55)
    ax.text(
        0.018,
        y_bot_rule - 0.32,
        "Evaluated on 818 SEN1-2 test pairs (seed=2025, num_workers=0, FP32 inference). Bold: best; underlined: second best.",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )
    ax.text(
        0.018,
        y_bot_rule - 0.68,
        r"Key findings: bf16's 7-bit mantissa caps 1px precision; s$\in$[0.8, 1.2] collapses (~28 px), confirming upstream trains with s=1.0.",
        ha="left",
        va="center",
        fontsize=fs_note,
        color="#444444",
    )

    _underline_text_objects(fig, ax, underline_targets)


def save_single(draw_fn, figsize, out_path):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    draw_fn(fig, ax)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_combined(out_path):
    fig = plt.figure(figsize=(17.6, 10.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.04], height_ratios=[1.28, 1.0], wspace=0.05, hspace=0.14)

    ax_tl = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    draw_table1_sen12(fig, ax_tl, compact=True)
    draw_table2_generalization(fig, ax_tr, compact=True)
    draw_table4_protocol_retest(fig, ax_bl, compact=True)
    draw_table3_soma_vs_crft(fig, ax_br, compact=True)

    ax_tl.set_title("(a) Table 1 Style: SEN1-2 Comparison (Paper vs. Ours)", fontsize=10.4, fontweight="bold", pad=6)
    ax_tr.set_title(r"(b) Table 4 Style: Zero-Shot Generalization (Ep.38 $\rightarrow$ +bf16 FT)", fontsize=10.4, fontweight="bold", pad=6)
    ax_bl.set_title("(c) Multi-Protocol & Valid-Mask Diagnostic (SEN1-2, seed=2025)", fontsize=10.4, fontweight="bold", pad=6)
    ax_br.set_title(r"(d) Unified 512$\times$512 Comparison: CRFT-512 vs. SOMA", fontsize=10.4, fontweight="bold", pad=6)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    parser = argparse.ArgumentParser(description="Plot booktabs-style SOMA reproduction tables.")
    parser.add_argument("--out-dir", type=str, default=default_out)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _configure_matplotlib()

    save_single(draw_table1_sen12, (9.0, 6.8), os.path.join(args.out_dir, "table1_sen12.png"))
    save_single(draw_table2_generalization, (8.4, 4.1), os.path.join(args.out_dir, "table2_generalization.png"))
    save_single(draw_table3_soma_vs_crft, (8.8, 3.6), os.path.join(args.out_dir, "table3_soma_vs_crft.png"))
    save_single(draw_table4_protocol_retest, (9.2, 4.2), os.path.join(args.out_dir, "table4_protocol_retest.png"))
    save_combined(os.path.join(args.out_dir, "soma_repro_combined.png"))


if __name__ == "__main__":
    main()
