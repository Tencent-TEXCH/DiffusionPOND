"""Portable, embedded-video comparison, including partial results."""

import html
import json
import re
from pathlib import Path


def gallery(cfg):
    out = Path(cfg["output"])
    esc = html.escape
    sampling = cfg["sampling"]
    step = re.search(r"global_step_(\d+)", cfg["checkpoint"])
    trained = "Step " + step[1] if step else "训练 checkpoint"
    labels = {"baseline": "训前 Pika", "trained": trained}
    names = {
        "combined": "平均 reward",
        "audio": "音频",
        "video": "画面",
        "overall": "综合",
    }
    sections = []
    ready = 0
    for case in cfg["cases"]:
        scorepath = out / "scores" / (case["id"] + ".json")
        scores = (
            json.loads(scorepath.read_text())["scores"] if scorepath.exists() else {}
        )
        cards = []
        paired = True
        for variant in labels:
            video = out / variant / (case["id"] + ".mp4")
            exists = video.exists() and video.with_suffix(".json").exists()
            paired &= exists
            media = (
                f'<video controls preload="metadata" src="{variant}/{case["id"]}.mp4"></video>'
                if exists
                else '<div class="pending">等待采样</div>'
            )
            metrics = scores.get(variant)
            text = (
                " · ".join(f"{names[k]} {metrics[k]:.4f}" for k in names)
                if metrics
                else "等待评分"
            )
            cards.append(
                f'<div><h3>{esc(labels[variant])}</h3>{media}<p class="metrics">{text}</p></div>'
            )
        ready += paired
        sections.append(
            f"<section><h2>{esc(case['id'])}</h2><p>{esc(case['prompt'])}</p>"
            f'<div class="grid">{"".join(cards)}</div></section>'
        )
    summary = out / "reward_summary.json"
    totals = "<p>全部评分完成后显示汇总。</p>"
    if summary.exists():
        values = json.loads(summary.read_text())
        rows = []
        for variant in labels:
            cells = "".join(f"<td>{values[variant][k]:.4f}</td>" for k in names)
            rows.append(f"<tr><th>{esc(labels[variant])}</th>{cells}</tr>")
        cells = "".join(
            f"<td>{values['trained'][k] - values['baseline'][k]:+.4f}</td>"
            for k in names
        )
        rows.append(f"<tr><th>训练后 − 训前</th>{cells}</tr>")
        totals = (
            "<table><thead><tr><th></th>"
            + "".join(f"<th>{v}</th>" for v in names.values())
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
    setting = (
        f"{sampling['width']}×{sampling['height']} · {sampling['steps']} 步 · "
        f"{sampling['requested_frames'] if sampling.get('trim_to_requested') else sampling['actual_frames']} 帧 / 24fps · seeds {sorted({c['seed'] for c in cfg['cases']})}"
    )
    settings_json = esc(json.dumps(sampling, ensure_ascii=False, indent=2))
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>训前 Pika vs {esc(trained)}</title>
<style>body{{font:16px system-ui;background:#111827;color:#e5e7eb;margin:32px auto;
padding:0 24px;max-width:1500px}}
section{{border-top:1px solid #374151;padding:24px 0}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}
video{{width:100%;background:#000;border-radius:8px}}
.pending{{padding:60px;background:#1f2937;text-align:center}}
.metrics,details{{color:#9ca3af;font-size:14px}}
table{{border-collapse:collapse;margin:24px 0;width:100%}}
td,th{{padding:12px;border-bottom:1px solid #374151;text-align:right}}
th:first-child{{text-align:left}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
@media(max-width:700px){{.grid{{grid-template-columns:1fr}}
td,th{{padding:6px}}}}</style>
<h1>训前 Pika vs {esc(trained)}</h1><p>{esc(setting)} · 已完成 {ready}/{len(cfg["cases"])} 对</p>
<p>每条视频均保留独立音轨，可分别播放比较。帧数与裁切设置见下方评测设置。</p>
{totals}<p class="metrics">VA-Judger：batch-invariant，正反位置各一次；分数范围 0–1，
平均 reward 为音频、画面、综合三者均值。</p>
<details><summary>评测设置与权重来源</summary><pre>{esc(cfg["checkpoint"])}
{settings_json}</pre></details>
{"".join(sections)}</html>"""
    temp = out / "index.html.tmp"
    temp.write_text(page)
    temp.replace(out / "index.html")
