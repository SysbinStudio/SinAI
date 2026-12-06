#!/usr/bin/env python3
"""把训练断点里的 loss 历史画成 Loss / PPL 曲线图。

只依赖 NumPy（项目本来就有），输出单文件 HTML：内联 SVG + 原生 JS，
不联网、不需要 matplotlib。浏览器打开即可悬停看每步数值、调平滑窗口、
切换 PPL 对数/线性轴，还能一键导出 SVG。

用法：
    python plot_training.py
    python plot_training.py --data checkpoints/chat.resume.npz \
        --out data/training_curves.html --window 25 --title "SinAI balanced"
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sinai_nn.paths import project_path, resolve_existing  # noqa: E402


def load_loss(path):
    """从 save_checkpoint 写出的 .npz 中读取逐步 loss 历史。"""
    data = np.load(path, allow_pickle=True)
    if "history" not in data.files:
        raise ValueError(f"{path} 中没有 history 字段")
    history = data["history"]
    if history.ndim == 0:
        history = history.item()
        if isinstance(history, dict):
            for key in ("loss", "history", "train_loss"):
                if key in history:
                    history = history[key]
                    break
    values = [float(v) for v in np.asarray(history).ravel() if np.isfinite(float(v))]
    if len(values) < 2:
        raise ValueError("history 至少需要 2 个数据点")
    return values


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — 训练曲线</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 20px 40px;
    background: #0d1220; color: #e8edf7;
    font-family: system-ui, "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  .wrap { max-width: 1140px; margin: 0 auto; }
  h1 { font-size: 22px; margin: 0 0 6px; letter-spacing: .3px; }
  .sub { color: #8996ad; font-size: 13px; margin-bottom: 20px; line-height: 1.7; }
  .cards { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }
  .card { background: #151d2e; border: 1px solid #263149; border-radius: 10px; padding: 12px 14px; }
  .card .label { color: #8996ad; font-size: 12px; }
  .card .value { font-size: 21px; font-weight: 650; margin-top: 5px; font-variant-numeric: tabular-nums; }
  .card .value.blue { color: #7fa8ff; }
  .card .value.orange { color: #ffa879; }
  .panel { background: #111827; border: 1px solid #263149; border-radius: 12px; padding: 14px 14px 8px; }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 18px; margin: 2px 4px 10px; font-size: 13px; color: #b6c0d2; }
  .toolbar label { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; }
  input[type=range] { width: 130px; accent-color: #5b8cff; }
  input[type=checkbox] { accent-color: #5b8cff; width: 15px; height: 15px; }
  button { background: #23304a; color: #dce5f5; border: 1px solid #3a4b6b; border-radius: 7px;
           padding: 6px 12px; font-size: 12px; cursor: pointer; }
  button:hover { background: #2e3e5e; }
  svg { width: 100%; height: auto; display: block; }
  #tip { position: fixed; pointer-events: none; z-index: 10; display: none;
         background: rgba(10,15,26,.96); border: 1px solid #3a4b6b; border-radius: 8px;
         padding: 9px 11px; font-size: 12px; line-height: 1.7; box-shadow: 0 8px 24px rgba(0,0,0,.45); }
  #tip b { color: #fff; }
  .foot { color: #77839a; font-size: 12px; margin-top: 12px; line-height: 1.7; }
  @media (max-width: 760px) { .cards { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
<div class="wrap">
  <h1>__TITLE__</h1>
  <div class="sub">数据源：__SOURCE__ · 共 __N__ 步 · Loss 为每步原始值，PPL = exp(Loss)；平滑线为移动平均（默认 25 步）</div>
  <div class="cards" id="cards"></div>
  <div class="panel">
    <div class="toolbar">
      <label>平滑窗口 <input id="win" type="range" min="1" max="100" value="__WIN__"><span id="winval">__WIN__</span> 步</label>
      <label><input id="raw" type="checkbox" checked> 原始 Loss</label>
      <label><input id="log" type="checkbox" checked> PPL 对数轴</label>
      <button id="export">导出 SVG</button>
    </div>
    <svg id="chart" viewBox="0 0 1080 610" role="img" aria-label="训练 Loss 与 PPL 曲线"></svg>
  </div>
  <div class="foot">鼠标悬停曲线可查看该步数值。PPL 用对数轴时纵轴跨度大但趋势清晰；取消勾选可切换为线性轴。</div>
</div>
<div id="tip"></div>
<script>
const LOSS = __LOSS__;
const N = LOSS.length;
const VBW = 1080, VBH = 610;
const M = {l: 76, r: 88, t: 46, b: 66};
const PW = VBW - M.l - M.r, PH = VBH - M.t - M.b;
const FONT = 'system-ui, "Segoe UI", "Microsoft YaHei", sans-serif';
const svg = document.getElementById('chart');
const tip = document.getElementById('tip');
let win = __WIN__, showRaw = true, pplLog = true, points = [];

function smooth(arr, w) {
  w = Math.max(1, Math.min(arr.length, w|0));
  const out = []; let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    sum += arr[i];
    if (i >= w) sum -= arr[i - w];
    out.push(sum / Math.min(i + 1, w));
  }
  return out;
}
function fmt(v) { return (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(3)); }
function txt(x, y, s, fill, size, anchor) {
  return `<text x="${x}" y="${y}" fill="${fill}" font-size="${size || 12}" font-family="${FONT}" text-anchor="${anchor || 'start'}">${s}</text>`;
}
function niceTicks(min, max, count) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].find(m => m * mag >= raw) * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 0.01; v += step) out.push(v);
  return out;
}
function draw() {
  const sm = smooth(LOSS, win);
  const ppl = sm.map(v => Math.exp(Math.min(v, 20)));
  const rawPpl = LOSS.map(v => Math.exp(Math.min(v, 20)));
  const lossMax = Math.max(...LOSS) * 1.06, lossMin = 0;
  const pplMax = Math.max(...rawPpl) * 1.06;
  const yL = v => M.t + (1 - (v - lossMin) / (lossMax - lossMin)) * PH;
  const yP = v => {
    if (pplLog) {
      const lo = Math.log10(1), hi = Math.log10(pplMax);
      return M.t + (1 - (Math.log10(Math.max(v, 1)) - lo) / (hi - lo)) * PH;
    }
    return M.t + (1 - (v - lossMin) / (pplMax - lossMin)) * PH;
  };
  const x = i => M.l + i / (N - 1) * PW;
  let g = '';
  g += `<defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#5b8cff" stop-opacity=".14"/>
        <stop offset="1" stop-color="#5b8cff" stop-opacity="0"/></linearGradient></defs>`;
  g += `<rect x="${M.l}" y="${M.t}" width="${PW}" height="${PH}" fill="#0f1728"/>`;
  for (const v of niceTicks(lossMin, lossMax, 6)) {
    const yy = yL(v);
    g += `<line x1="${M.l}" y1="${yy}" x2="${M.l+PW}" y2="${yy}" stroke="#24304a" stroke-width="1"/>`;
    g += txt(M.l - 10, yy + 4, fmt(v), '#8fa0bb', 12, 'end');
  }
  const pplTicks = pplLog
    ? Array.from({length: Math.ceil(Math.log10(pplMax)) + 1}, (_, i) => Math.pow(10, i)).filter(v => v <= pplMax * 1.001)
    : niceTicks(0, pplMax, 6);
  for (const v of pplTicks) {
    const yy = yP(v);
    g += txt(M.l + PW + 10, yy + 4, v >= 1000 ? (v/1000).toFixed(0)+'k' : fmt(v), '#c99a80', 12, 'start');
  }
  for (let k = 0; k <= 5; k++) {
    const xx = M.l + k / 5 * PW, step = Math.round(k / 5 * (N - 1)) + 1;
    g += `<line x1="${xx}" y1="${M.t}" x2="${xx}" y2="${M.t+PH}" stroke="#1d283e" stroke-width="1"/>`;
    g += txt(xx, M.t + PH + 22, String(step), '#8fa0bb', 12, 'middle');
  }
  g += txt(M.l + PW / 2, VBH - 16, '训练步数 (step)', '#8fa0bb', 12, 'middle');
  g += txt(20, M.t + PH / 2, 'Loss', '#7fa8ff', 13, 'middle');
  g += txt(VBW - 18, M.t + PH / 2, 'PPL', '#ffa879', 13, 'middle');
  const path = (vals, map) => vals.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + map(v).toFixed(1)).join(' ');
  g += `<path d="${path(sm, yL)} L ${x(N-1)} ${M.t+PH} L ${M.l} ${M.t+PH} Z" fill="url(#fade)"/>`;
  if (showRaw) g += `<path d="${path(LOSS, yL)}" fill="none" stroke="#6f95e8" stroke-opacity=".34" stroke-width="1.3"/>`;
  g += `<path d="${path(sm, yL)}" fill="none" stroke="#7fa8ff" stroke-width="2.2" stroke-linejoin="round"/>`;
  g += `<path d="${path(ppl, yP)}" fill="none" stroke="#ffa879" stroke-width="2.2" stroke-linejoin="round"/>`;
  let bi = 0; for (let i = 1; i < N; i++) if (sm[i] < sm[bi]) bi = i;
  g += `<circle cx="${x(bi)}" cy="${yL(sm[bi])}" r="4" fill="#3ddc97" stroke="#0f1728" stroke-width="2"/>`;
  g += txt(Math.min(x(bi) + 9, M.l + PW - 96), Math.max(yL(sm[bi]) - 10, M.t + 12),
           `最低平滑 ${sm[bi].toFixed(3)} @ ${bi+1}`, '#3ddc97', 11);
  const lx = M.l + 12, ly = M.t + 16;
  g += `<rect x="${lx}" y="${ly}" width="206" height="52" rx="6" fill="#131c2e" fill-opacity=".9" stroke="#2c3a56"/>`;
  g += `<line x1="${lx+12}" y1="${ly+17}" x2="${lx+38}" y2="${ly+17}" stroke="#7fa8ff" stroke-width="2.2"/>`;
  g += txt(lx + 45, ly + 21, `平滑 Loss (窗口 ${win})`, '#cfd9ec', 12);
  g += `<line x1="${lx+12}" y1="${ly+37}" x2="${lx+38}" y2="${ly+37}" stroke="#ffa879" stroke-width="2.2"/>`;
  g += txt(lx + 45, ly + 41, `平滑 PPL = exp(Loss)`, '#cfd9ec', 12);
  g += `<rect id="hit" x="${M.l}" y="${M.t}" width="${PW}" height="${PH}" fill="transparent"/>`;
  g += `<g id="hover" style="display:none">
          <line id="hline" y1="${M.t}" y2="${M.t+PH}" stroke="#9fb4d8" stroke-opacity=".5" stroke-dasharray="4 4"/>
          <circle id="hdot1" r="5" fill="#7fa8ff" stroke="#0f1728" stroke-width="2"/>
          <circle id="hdot2" r="5" fill="#ffa879" stroke="#0f1728" stroke-width="2"/>
        </g>`;
  svg.innerHTML = g;
  points = {sm, ppl, x, yL, yP};
  document.getElementById('hit').addEventListener('mousemove', onMove);
  document.getElementById('hit').addEventListener('mouseleave', () => {
    tip.style.display = 'none';
    document.getElementById('hover').style.display = 'none';
  });
  const best = Math.min(...sm), last = sm[N-1];
  document.getElementById('cards').innerHTML = [
    ['训练步数', N + ' 步', ''],
    ['最低平滑 Loss', fmt(best), 'blue'],
    ['最低平滑 PPL', fmt(Math.exp(best)), 'orange'],
    ['最终平滑 Loss', fmt(last), 'blue'],
    ['最终平滑 PPL', fmt(Math.exp(last)), 'orange'],
  ].map(c => `<div class="card"><div class="label">${c[0]}</div><div class="value ${c[2]}">${c[1]}</div></div>`).join('');
}
function onMove(ev) {
  const r = svg.getBoundingClientRect();
  const px = (ev.clientX - r.left) * VBW / r.width;
  const i = Math.max(0, Math.min(N - 1, Math.round((px - M.l) / PW * (N - 1))));
  const hx = points.x(i);
  const hover = document.getElementById('hover');
  hover.style.display = '';
  const line = document.getElementById('hline');
  line.setAttribute('x1', hx); line.setAttribute('x2', hx);
  const d1 = document.getElementById('hdot1'), d2 = document.getElementById('hdot2');
  d1.setAttribute('cx', hx); d1.setAttribute('cy', points.yL(points.sm[i]));
  d2.setAttribute('cx', hx); d2.setAttribute('cy', points.yP(points.ppl[i]));
  tip.innerHTML = `<b>第 ${i+1} 步</b><br>原始 Loss ${LOSS[i].toFixed(4)}<br>
    平滑 Loss ${points.sm[i].toFixed(4)}<br>平滑 PPL ${points.ppl[i].toFixed(2)}`;
  tip.style.display = 'block';
  const tr = tip.getBoundingClientRect();
  tip.style.left = Math.min(ev.clientX + 16, window.innerWidth - tr.width - 12) + 'px';
  tip.style.top = Math.max(8, ev.clientY - tr.height - 12) + 'px';
}
document.getElementById('win').addEventListener('input', e => {
  win = +e.target.value;
  document.getElementById('winval').textContent = win;
  draw();
});
document.getElementById('raw').addEventListener('change', e => { showRaw = e.target.checked; draw(); });
document.getElementById('log').addEventListener('change', e => { pplLog = e.target.checked; draw(); });
document.getElementById('export').addEventListener('click', () => {
  const clone = svg.cloneNode(true);
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', VBW); clone.setAttribute('height', VBH);
  const h = clone.querySelector('#hover'); if (h) h.remove();
  const hit = clone.querySelector('#hit'); if (hit) hit.remove();
  const blob = new Blob(['<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone)],
                        {type: 'image/svg+xml;charset=utf-8'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'training_curves.svg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
draw();
</script>
</body>
</html>
"""


def build_html(loss, window, title, source):
    html = TEMPLATE
    for key, value in (
        ("__TITLE__", title),
        ("__SOURCE__", source),
        ("__N__", str(len(loss))),
        ("__WIN__", str(window)),
        ("__LOSS__", json.dumps([round(v, 6) for v in loss])),
    ):
        html = html.replace(key, value)
    return html


def main():
    parser = argparse.ArgumentParser(description="从训练断点生成 Loss / PPL 曲线图（单文件 HTML）")
    parser.add_argument("--data", default="checkpoints/chat.resume.npz", help="断点 .npz 路径")
    parser.add_argument("--out", default="data/training_curves.html", help="输出 HTML 路径")
    parser.add_argument("--window", type=int, default=25, help="默认平滑窗口（1-100）")
    parser.add_argument("--title", default="SinAI 训练曲线", help="图表标题")
    args = parser.parse_args()

    data_path = resolve_existing(args.data)
    if not os.path.exists(data_path):
        parser.error(f"找不到断点文件：{data_path}")
    out_path = project_path(args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    loss = load_loss(data_path)
    window = max(1, min(100, args.window))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(build_html(loss, window, args.title, os.path.basename(data_path)))

    best = min(loss)
    smooth = sum(loss[-window:]) / min(window, len(loss))
    print(f"已生成：{out_path}")
    print(f"数据：{len(loss)} 步 · 最低原始 Loss {best:.4f} (PPL {math.exp(best):.2f})")
    print(f"末尾 {window} 步平均 Loss {smooth:.4f} (PPL {math.exp(smooth):.2f})")


if __name__ == "__main__":
    main()
