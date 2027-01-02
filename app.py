"""ボートレース予想(Streamlit)。平和島・多摩川。
- 一覧(表紙)でレースを選ぶと詳細ページへ。展示タイムは、ボタンで公式サイトから取り込む/手入力で、その場で再計算する。
- 予想の計算は predict.py と同じもの(指数v4)。成績データは、GitHub Actionsが毎朝更新する。
"""
import datetime as dt
import itertools
import json
import os
import re
import threading
import unicodedata

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import features as ft
import fetch as fetchmod
import predict as P
from parse import parse_b

JST = dt.timezone(dt.timedelta(hours=9))
NAMES = {"04": "平和島", "05": "多摩川"}
DEFAULT_V = "05"   # 両方の場が開催の日に、最初に表示する場
BOAT = ["#ffffff", "#1a1a1a", "#d93025", "#1a56db", "#f4c20d", "#1e9e4a"]
EMOJI = ["⚪", "⚫", "🔴", "🔵", "🟡", "🟢"]
KIM = [("逃げ", "p_nige", "#0e7490"), ("差し", "p_sashi", "#f59e0b"), ("まくり", "p_makuri", "#e11d48"),
       ("まくり差し", "p_mz", "#7c3aed"), ("その他", "p_other", "#94a3b8")]
@st.cache_resource
def _get_lock():
    """予想の計算中に、別の計算が割り込まないようにするための鍵。
    ページの更新のたびにこのファイルは読み直されるので、鍵も作り直されると意味がない(平和島と多摩川の結果が混ざる原因になる)。
    cache_resource に入れて、全員・全回で同じ鍵を使う。"""
    return threading.Lock()


LOCK = _get_lock()

st.set_page_config(page_title="ボートレース予想", page_icon="🚤", layout="wide")
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Dela+Gothic+One&family=Zen+Antique&display=swap');   /* 演出用の漫画書体 */
  :root { color-scheme: dark; }
  .stApp {
    background:
      radial-gradient(900px 480px at 8% -8%, rgba(34,211,238,.16), transparent 62%),
      radial-gradient(800px 460px at 100% 0%, rgba(99,102,241,.18), transparent 58%),
      radial-gradient(700px 500px at 50% 115%, rgba(14,116,144,.14), transparent 60%),
      linear-gradient(180deg,#06080c 0%,#0a0f17 55%,#06080c 100%);
    background-attachment: fixed;
    color: #e8edf5;
  }
  header[data-testid="stHeader"] { background: transparent; }
  .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
  .stApp div[data-testid="stMarkdownContainer"], .stApp div[data-testid="stCaptionContainer"] { color: #e8edf5; }
  .stApp h2, .stApp h3 { letter-spacing: .03em; }
  .stApp h2 { border-left: 4px solid #22d3ee; padding-left: 12px; }
  .stButton button, .stFormSubmitButton button { background: rgba(34,211,238,.10); border: 1px solid #22d3ee; color: #67e8f9; border-radius: 999px; }
  .stButton button:hover, .stFormSubmitButton button:hover { background: rgba(34,211,238,.22); border-color: #67e8f9; color: #fff; }
  div[data-testid="stExpander"], div[data-testid="stDataFrame"] { background: rgba(17,21,28,.72); border: 1px solid #232a36; border-radius: 14px; }
  div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
  .hero { background: linear-gradient(135deg,#0a1426 0%,#0f2a4d 55%,#0b5d73 135%); border:1px solid #1c2b44; border-radius:16px; padding:18px 22px; margin-bottom:12px; box-shadow:0 14px 40px -18px rgba(34,211,238,.35); }
  .hero h1 { color:#fff; font-size:1.7rem; margin:0; letter-spacing:.04em; }
  .hero p { color:#a9bddb; margin:6px 0 0; font-size:.9rem; }
  .wrap { overflow-x:auto; border:1px solid #232a36; border-radius:14px; background:#11151c; box-shadow:0 8px 24px -16px #000; margin:6px 0 10px; }
  .wrap table { border-collapse:collapse; width:100%; font-size:.82rem; font-variant-numeric:tabular-nums; }
  .wrap th { background:#0d1219; color:#9fb0c6; font-weight:600; font-size:.74rem; letter-spacing:.03em; text-align:right; padding:8px 10px; border-bottom:1px solid #232a36; white-space:nowrap; }
  .wrap td { text-align:right; padding:7px 10px; border-bottom:1px solid #1b212b; white-space:nowrap; color:#e8edf5; }
  .wrap th.l, .wrap td.l { text-align:left; }
  .wrap tr:last-child td { border-bottom:0; }
  .wrap td.race { font-weight:700; color:#22d3ee; font-size:1.05em; }
  .wrap td.hot { color:#fbbf24; background:rgba(251,191,36,.14); font-weight:700; }
  .wrap td.good { color:#34d399; background:rgba(52,211,153,.14); font-weight:700; }
  @media (max-width:640px) { .wrap.evt th, .wrap.evt td { padding-left:6px; padding-right:6px; } }
  .wrap.evx td:first-child:not(:only-child) { vertical-align:middle; } .wrap.evx td.l { white-space:normal; line-height:1.45; } .wrap.evx:not(.evl) td:nth-child(2).l { min-width:9.5em; } .wrap.evl td:first-child { min-width:10.5em; }
  .wrap.evg th { line-height:1.3; } .wrap.evg td:not(:first-child) { text-align:center; } .wrap.evg th:not(:first-child) { text-align:center; }
  @media (max-width:640px) { .wrap.evg th { padding-left:3px; padding-right:3px; letter-spacing:0; } }
  .stApp [data-testid="stButtonGroup"] button { background-color:#11151c; border-color:#4b5a70; color:#e8edf5; }
  .stApp [data-testid="stButtonGroup"] button:is([data-selected], [aria-pressed="true"], [aria-checked="true"], [data-testid$="Active"]) { background-color:#0e5a6b; border-color:#22d3ee; color:#fff; }
  .stApp div[data-testid="stAlertContainer"] { background-color:#16263a; color:#e8edf5; }
  .stApp div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background-color:#3a2f12; }
  .stApp div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background-color:#123322; }
  .stApp div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background-color:#431a1c; }
  .rl { color:#22d3ee; text-decoration:none; border-bottom:1px dashed #22d3ee; }
  .rl:hover { color:#fff; }
  .chip { display:inline-grid; place-items:center; width:22px; height:22px; border-radius:6px; font-size:12px; font-weight:700; border:1px solid rgba(255,255,255,.35); margin-right:2px; }
  .seg { display:flex; height:18px; border-radius:9px; overflow:hidden; background:#232a36; margin:6px 0; }
  .seg span { display:block; height:100%; }
  .legend { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:.8rem; margin-bottom:8px; }
  .legend i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:5px; }
  .card { border:1px solid #232a36; border-radius:14px; background:#11151c; padding:12px 16px; box-shadow:0 8px 24px -16px #000; margin-bottom:10px; }
  .card h4 { margin:0 0 6px; font-size:.95rem; }
  .tag { display:inline-block; padding:3px 10px; margin:2px 6px 2px 0; border-radius:10px; border-left:3px solid #22d3ee; background:#0d1219; font-size:.85rem; }
  .tag.warn { border-left-color:#fbbf24; color:#fbbf24; }
  /* 熱い条件の演出(パチンコの信頼度の色: 青<緑<赤<金<虹) */
  @keyframes fxGlow { 0%,100% { filter:brightness(1); } 50% { filter:brightness(1.35); } }
  @keyframes fxPop { 0% { transform:scale(.2); opacity:0; } 70% { transform:scale(1.25); opacity:1; } 100% { transform:scale(1); opacity:1; } }
  @keyframes fxCut { 0% { transform:translateX(120%) skewX(-10deg); opacity:0; } 65% { transform:translateX(-3%) skewX(-10deg); opacity:1; }
                     100% { transform:translateX(0) skewX(-10deg); opacity:1; } }
  @keyframes fxFlash { 0% { opacity:0; } 8% { opacity:.92; } 100% { opacity:0; visibility:hidden; } }
  @keyframes fxShake { 0%,100% { transform:translateX(0); } 20% { transform:translateX(-3px) rotate(-2deg); } 40% { transform:translateX(3px) rotate(2deg); }
                       60% { transform:translateX(-2px); } 80% { transform:translateX(2px); } }
  @keyframes fxShine { 0% { left:-60%; } 60%,100% { left:130%; } }
  @keyframes fxRainbow { 0% { background-position:0% 50%; } 100% { background-position:200% 50%; } }
  @keyframes fxSlide { 0% { background-position:0 0; } 100% { background-position:44px 44px; } }
  .hb { display:inline-block; border-radius:50%; vertical-align:middle; flex:0 0 auto; }
  .hb.white { background:radial-gradient(circle at 35% 30%,#fff 0 14%,#d8dde5 45%,#8d96a3); }
  .hb.pre { background:transparent; border:2px dashed #4b5563; box-sizing:border-box; }
  .hb.blue { background:radial-gradient(circle at 35% 30%,#fff 0 12%,#4fb3ff 45%,#174a9c); box-shadow:0 0 6px #38aaff; animation:fxGlow 1.8s infinite; }
  .hb.green { background:radial-gradient(circle at 35% 30%,#fff 0 12%,#4ade80 45%,#11632f); box-shadow:0 0 7px #22c55e; animation:fxGlow 1.5s infinite; }
  .hb.red { background:radial-gradient(circle at 35% 30%,#fff 0 12%,#ff5a4f 45%,#9e0d14); box-shadow:0 0 9px #ff3b3b; animation:fxGlow 1.1s infinite; }
  .hb.gold { background:radial-gradient(circle at 35% 30%,#fff 0 12%,#ffe27a 40%,#b8860b 80%,#6e4c00); box-shadow:0 0 11px #ffc400; animation:fxGlow .9s infinite; }
  .hb.rainbow { background:radial-gradient(circle at 35% 30%,rgba(255,255,255,.95) 0 10%,transparent 38%), conic-gradient(#ff3b3b,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b);
               box-shadow:0 0 0 2px #fff, 0 0 14px 4px rgba(255,255,255,.8); animation:fxMyst 2s linear infinite; }
  .fxb { display:inline-flex; align-items:center; gap:4px; padding:2px 8px 2px 3px; border-radius:999px; font-weight:800; font-size:.78rem;
         background:#0d1219; border:1px solid #2a3342; white-space:nowrap; margin:1px 3px 1px 0; }
  .fxw { font-weight:900; }
  .fxw.blue { color:#5cbcff; } .fxw.green { color:#4ade80; } .fxw.red { color:#ff4d4d; text-shadow:0 0 6px rgba(255,60,60,.7); }
  .fxw.gold { background:linear-gradient(180deg,#fff7c2,#ffd54a 45%,#c98a00 55%,#ffe58a); -webkit-background-clip:text; background-clip:text; color:transparent;
              filter:drop-shadow(0 0 3px rgba(255,200,0,.8)); }
  .fxw.rainbow { background:linear-gradient(90deg,#ff3b3b,#ff9f1a,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b); background-size:200% 100%; -webkit-background-clip:text; background-clip:text; color:transparent;
               -webkit-text-stroke:.6px #000; filter:drop-shadow(0 0 4px rgba(255,255,255,.8)); animation:fxRainbow 2s linear infinite; }
  .fxw.gold, .fxw.rainbow { text-shadow:none !important; }
  .fxw.rainbow.big { -webkit-text-stroke:1.2px #000; }
  .fxw.big { font-size:2rem; letter-spacing:.06em; display:inline-block; }
  .fxcut.red .fxw.big, .fxcut.gold .fxw.big, .fxcut.rainbow .fxw.big { animation:fxShake .55s ease-in-out infinite; }
  .fxcut.rainbow .fxw.big { animation:fxShake .55s ease-in-out infinite, fxRainbow 2s linear infinite; }
  .fxseq { margin:6px 0 14px; }
  .fxsteps { display:flex; gap:6px; margin-bottom:6px; }
  .fxsteps .st { padding:3px 10px; border-radius:6px; font-size:.75rem; font-weight:900; color:#fff; background:#1f2733; border:1px solid #3a4556;
                 animation:fxPop .3s ease-out both; }
  .fxsteps .st.blue { background:#1f5fbf; } .fxsteps .st.green { background:#15803d; } .fxsteps .st.red { background:#c4161c; }
  .fxsteps .st.gold { background:linear-gradient(180deg,#ffe27a,#b8860b); color:#3b2600; }
  .fxsteps .st.rainbow { background:linear-gradient(90deg,#ff3b3b,#ff9f1a,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b); background-size:200% 100%; color:#fff; text-shadow:0 1px 2px #000; }
  .fxcut { border-radius:12px; padding:4px; position:relative; overflow:hidden; animation:fxCut .45s cubic-bezier(.2,.9,.3,1.2) both; }
  .fxcut .in { transform:skewX(10deg); background:rgba(10,14,20,.88); border-radius:9px; padding:10px 16px; color:#fff; text-shadow:0 2px 4px rgba(0,0,0,.6); }
  .fxcut.blue { background:linear-gradient(135deg,#0b2a5c,#4fb3ff); }
  .fxcut.green { background:linear-gradient(135deg,#0a3d1d,#4ade80); }
  .fxcut.red { background:linear-gradient(135deg,#7a0a0f,#ff4d3d); box-shadow:0 0 16px rgba(255,59,59,.6); }
  .fxcut.gold { background:linear-gradient(135deg,#6e4c00,#ffe27a 40%,#c98a00 60%,#fff2b0); box-shadow:0 0 20px rgba(255,196,0,.7); }
  .fxcut.rainbow { background:linear-gradient(90deg,#ff3b3b,#ff9f1a,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b); background-size:200% 100%; box-shadow:0 0 24px 4px rgba(255,255,255,.7); animation:fxCut .45s cubic-bezier(.2,.9,.3,1.2) both, fxRainbow 2s linear infinite; }
  .fxcut::after { content:""; position:absolute; top:0; left:-60%; width:35%; height:100%; pointer-events:none;
                  background:linear-gradient(100deg,transparent,rgba(255,255,255,.35),transparent); animation:fxShine 2.6s ease-in-out infinite; }
  @keyframes fxFall0 { 0% { transform:translate(0,-8vh) rotate(0); opacity:1; } 85% { opacity:1; } 100% { transform:translate(-110px,105vh) rotate(-640deg); opacity:0; } }
  @keyframes fxFall1 { 0% { transform:translate(0,-8vh) rotate(0); opacity:1; } 85% { opacity:1; } 100% { transform:translate(-40px,105vh) rotate(420deg); opacity:0; } }
  @keyframes fxFall2 { 0% { transform:translate(0,-8vh) rotate(0); opacity:1; } 85% { opacity:1; } 100% { transform:translate(30px,105vh) rotate(-300deg); opacity:0; } }
  @keyframes fxFall3 { 0% { transform:translate(0,-8vh) rotate(0); opacity:1; } 85% { opacity:1; } 100% { transform:translate(100px,105vh) rotate(720deg); opacity:0; } }
  @keyframes fxFlip { 0%,100% { transform:scaleX(1); } 50% { transform:scaleX(.15); } }
  @keyframes fxSpin { 0% { transform:rotate(0); } 100% { transform:rotate(360deg); } }
  @keyframes fxIn { 0% { opacity:0; transform:scale(.4) rotate(0); } 100% { opacity:1; transform:scale(1) rotate(40deg); } }
  .fxconf { position:fixed; inset:0; pointer-events:none; z-index:99998; overflow:hidden; }
  .fxconf i { position:absolute; top:0; display:block; animation-timing-function:cubic-bezier(.25,.5,.5,1); animation-fill-mode:both; }
  .fxconf i.k0 { animation-name:fxFall0; } .fxconf i.k1 { animation-name:fxFall1; } .fxconf i.k2 { animation-name:fxFall2; } .fxconf i.k3 { animation-name:fxFall3; }
  .fxconf i b { display:block; width:100%; height:100%; animation:fxFlip .7s linear infinite; }
  .fxwrap { position:relative; isolation:isolate; }
  .fxrays { position:absolute; left:50%; top:50%; width:760px; height:760px; margin:-380px 0 0 -380px; z-index:-1; pointer-events:none; border-radius:50%;
            -webkit-mask:radial-gradient(circle,#000 0 18%,transparent 62%); mask:radial-gradient(circle,#000 0 18%,transparent 62%);
            animation:fxIn .6s ease-out both; }
  .fxrays::before { content:""; position:absolute; inset:0; border-radius:50%;
                    background:repeating-conic-gradient(rgba(255,70,70,.55) 0 6deg,transparent 6deg 14.4deg,rgba(255,225,0,.55) 14.4deg 20.4deg,transparent 20.4deg 28.8deg,rgba(60,220,130,.55) 28.8deg 34.8deg,transparent 34.8deg 43.2deg,rgba(43,183,255,.55) 43.2deg 49.2deg,transparent 49.2deg 57.6deg,rgba(190,100,255,.55) 57.6deg 63.6deg,transparent 63.6deg 72deg); animation:fxSpin 9s linear infinite; }
  /* 全画面カットイン: 斜めの帯が右から飛び込み、少し止まって左へ抜ける */
  @keyframes fxCiBand { 0% { transform:translateX(110%) skewY(-7deg); } 14% { transform:translateX(0) skewY(-7deg); } 80% { transform:translateX(-2%) skewY(-7deg); }
                        100% { transform:translateX(-115%) skewY(-7deg); } }
  @keyframes fxCiFace { 0% { transform:translateX(60px) scale(1.25); } 16% { transform:translateX(0) scale(1); } 80% { transform:translateX(-8px) scale(1.03); } 100% { transform:translateX(-8px) scale(1.03); } }
  @keyframes fxCiWrap { 0%,99% { visibility:visible; } 100% { visibility:hidden; } }
  @keyframes fxLines { 0% { background-position:0 0; } 100% { background-position:-400px 0; } }
  .fxci { position:fixed; inset:0; z-index:99997; pointer-events:none; display:flex; align-items:center; overflow:hidden; animation:fxCiWrap 1.7s linear both; }
  .fxci .band { width:100%; height:190px; position:relative; animation:fxCiBand 1.7s cubic-bezier(.2,.8,.3,1) both; box-shadow:0 0 0 4px rgba(255,255,255,.85), 0 10px 40px rgba(0,0,0,.7); }
  .fxci .band::before { content:""; position:absolute; inset:0; opacity:.5; animation:fxLines .35s linear infinite;
                        background:repeating-linear-gradient(90deg,transparent 0 22px,rgba(255,255,255,.55) 22px 25px,transparent 25px 61px,rgba(255,255,255,.3) 61px 63px); }
  .fxci .row { position:relative; height:100%; display:flex; align-items:center; gap:26px; padding:0 8%; transform:skewY(7deg); }
  .fxci .face { width:138px; height:166px; border-radius:10px; overflow:hidden; border:4px solid #fff; box-shadow:0 6px 22px rgba(0,0,0,.6);
                background:#1f2733; flex:0 0 auto; animation:fxCiFace 1.7s ease-out both; display:flex; align-items:center; justify-content:center; }
  .fxci .face img { width:100%; height:100%; object-fit:cover; }
  .fxci .nm { color:#fff; font-size:2.6rem; font-weight:900; letter-spacing:.08em; text-shadow:0 3px 0 #000, 0 0 14px rgba(0,0,0,.8); line-height:1.15; }
  .fxci .sub { color:#fff; font-size:1rem; font-weight:800; opacity:.9; text-shadow:0 2px 4px #000; }
  .fxci.blue .band { background:linear-gradient(90deg,#0b2a5c,#1f6fd1 50%,#0b2a5c); }
  .fxci.green .band { background:linear-gradient(90deg,#0a3d1d,#16a34a 50%,#0a3d1d); }
  .fxci.red .band { background:linear-gradient(90deg,#5a0508,#e0262c 50%,#5a0508); }
  .fxci.gold .band { background:linear-gradient(90deg,#5c3d00,#e0a800 35%,#fff0a0 50%,#e0a800 65%,#5c3d00); }
  .fxci.rainbow .band { background:linear-gradient(90deg,#ff3b3b,#ff9f1a,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b); background-size:200% 100%; box-shadow:0 0 0 5px #fff, 0 0 40px 10px rgba(255,255,255,.7); animation:fxCiBand 1.7s cubic-bezier(.2,.8,.3,1) both, fxRainbow 2s linear infinite; }
  .fxci.rainbow .nm { -webkit-text-stroke:1px #000; }
  /* 開幕の演出ステージ: 大時計 → スリット → 文字ストック の順に場面が切り替わる */
  @keyframes fxScene { 0% { opacity:0; } 8% { opacity:1; } 88% { opacity:1; } 100% { opacity:0; visibility:hidden; } }
  @keyframes fxSceneStay { 0% { opacity:0; } 100% { opacity:1; } }
  @keyframes fxHand { 0% { transform:rotate(0); } 100% { transform:rotate(360deg); } }
  @keyframes fxBoatGo { 0% { transform:translateX(-620px); } 100% { transform:translateX(0); } }
  @keyframes fxDim { 0% { opacity:0; } 100% { opacity:.35; } }
  .fxstage { position:relative; height:168px; margin:6px 0 10px; border-radius:14px; overflow:hidden;
             background:radial-gradient(ellipse at 50% 120%,#13324f,#070b12 70%); border:1px solid #232a36; }
  .fxstage .sc { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; gap:28px; animation:fxScene 1s linear both; }
  .fxstage .sc.stay { animation-name:fxSceneStay; animation-duration:.3s; }
  .fxstage .lbl { position:absolute; left:12px; top:8px; font-size:.72rem; font-weight:800; color:#8b97a8; letter-spacing:.15em; }
  .fxclock { width:128px; height:128px; border-radius:50%; position:relative; background:radial-gradient(circle,#fdfdfd 0 62%,#d9dee6 63%);
             box-shadow:0 0 0 7px #e5e7eb, 0 0 22px 4px rgba(255,255,255,.25); }
  .fxclock.red { box-shadow:0 0 0 7px #e0262c, 0 0 26px 6px rgba(255,59,59,.7); }
  .fxclock.gold { box-shadow:0 0 0 7px #ffc400, 0 0 30px 8px rgba(255,196,0,.8); }
  .fxclock.rainbow { box-shadow:0 0 0 7px #ffd54a, 0 0 34px 10px rgba(255,170,0,.9); }
  .fxclock .tk { position:absolute; left:50%; top:4px; width:3px; height:10px; margin-left:-1.5px; background:#333; transform-origin:50% 60px; }
  .fxclock .hd { position:absolute; left:50%; bottom:50%; width:5px; height:54px; margin-left:-2.5px; background:#e0262c; border-radius:3px;
                 transform-origin:50% 100%; animation:fxHand 1.1s linear both; }
  .fxclock .ctr { position:absolute; left:50%; top:50%; width:14px; height:14px; margin:-7px; border-radius:50%; background:#222; }
  .fxgo { font-size:2.6rem; font-weight:900; letter-spacing:.1em; color:#fff; text-shadow:0 0 14px rgba(255,255,255,.7); animation:fxPop .3s ease-out both; }
  .fxslit { position:relative; width:88%; height:118px; margin-top:-14px; }
  .fxslit .ln { position:absolute; top:-6px; bottom:-6px; left:72%; border-left:3px dashed rgba(255,255,255,.55); }
  .fxslit .bt { position:absolute; height:18px; width:58px; border-radius:3px 12px 12px 3px; font-size:.75rem; font-weight:900; line-height:18px;
                text-align:center; animation:fxBoatGo .8s cubic-bezier(.2,.7,.3,1) both; }
  .fxstock { display:flex; gap:12px; }
  .fxstock span { width:70px; height:78px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:2.6rem; font-weight:900;
                  background:#1a2230; color:#3a4556; border:2px solid #2a3342; }
  .fxstock span.on { color:#fff; background:linear-gradient(180deg,#2a6fd6,#0b2a5c); border-color:#8ccfff; animation:fxPop .3s ease-out both; text-shadow:0 0 8px rgba(255,255,255,.7); }
  .fxstock.red span.on { background:linear-gradient(180deg,#ff4d3d,#7a0a0f); border-color:#ffb3a8; }
  .fxstock.gold span.on { background:linear-gradient(180deg,#fff0a0,#e0a800 50%,#8a6000); border-color:#fff3b8; color:#3b2600; text-shadow:0 1px 0 #fff8d0; }
  .fxstock.rainbow span.on { background:linear-gradient(90deg,#ff3b3b,#ff9f1a,#ffe600,#3ddc84,#2bb7ff,#7a5cff,#ff3bd4,#ff3b3b); background-size:200% 100%; border-color:#fff; color:#fff; -webkit-text-stroke:1.5px #000; animation:fxPop .3s ease-out both, fxRainbow 2s linear infinite;
                           box-shadow:0 0 14px 3px rgba(255,180,0,.9); }
  /* ボートレース漫画風: スクリーントーン・集中線・トゲ吹き出し・擬音、1マーク旋回、引き波、実況テロップ */
  @keyframes fxTurn { 0% { offset-distance:0%; } 100% { offset-distance:100%; } }
  @keyframes fxSpray { 0% { opacity:0; transform:scale(.3); } 20% { opacity:.95; } 100% { opacity:0; transform:scale(1.8); } }
  @keyframes fxTicker { 0% { transform:translateX(100%); } 100% { transform:translateX(-110%); } }
  @keyframes fxOno { 0% { transform:scale(2.4) rotate(-14deg); opacity:0; } 30% { transform:scale(.9) rotate(-8deg); opacity:1; }
                     40%,100% { transform:scale(1) rotate(-8deg); opacity:1; } }
  @keyframes fxWave { 0% { background-position:0 0; } 100% { background-position:-120px 0; } }
  .fxwater { background:repeating-linear-gradient(170deg,rgba(255,255,255,.05) 0 2px,transparent 2px 14px), linear-gradient(180deg,#0d4c7a,#06263f);
             animation:fxWave 1.2s linear infinite; }
  .fxturn { position:relative; width:420px; height:150px; }
  .fxturn .mk { position:absolute; left:278px; top:54px; width:30px; height:30px; border-radius:50%;
                background:radial-gradient(circle at 35% 30%,#fff 0 10%,#ff8a1f 40%,#b34700); box-shadow:0 0 0 3px rgba(255,255,255,.35), 0 0 14px #ff8a1f; }
  .fxturn .bo, .fxturn .sp { position:absolute; left:0; top:0; offset-path:path("M 10 30 L 270 30 C 345 30 345 110 270 110 L 40 110"); offset-rotate:auto;
                             animation:fxTurn 1.1s cubic-bezier(.35,.1,.45,1) both; }
  .fxturn .bo { width:46px; height:18px; border-radius:3px 12px 12px 3px; font-size:.75rem; font-weight:900; line-height:18px; text-align:center; z-index:2; }
  .fxturn .sp { width:44px; height:26px; border-radius:50%; background:radial-gradient(ellipse,rgba(255,255,255,.95) 0 25%,rgba(200,235,255,.55) 50%,transparent 70%); }
  .fxturn .sp i { position:absolute; inset:0; border-radius:50%; background:inherit; animation:fxSpray .5s ease-out infinite; }
  .fxono { position:absolute; font-weight:900; color:#fff; -webkit-text-stroke:2px #000; paint-order:stroke fill; text-shadow:4px 4px 0 #000;
           letter-spacing:-.02em; animation:fxOno .5s ease-out both; white-space:nowrap; font-style:italic; }
  .fxslit .bt::before { content:""; position:absolute; right:100%; top:3px; width:90px; height:12px; border-radius:6px 0 0 6px;
                        background:linear-gradient(90deg,transparent,rgba(255,255,255,.75)); }
  .fxtick { position:absolute; left:0; right:0; bottom:0; height:24px; background:rgba(0,0,0,.75); border-top:2px solid #e0262c; overflow:hidden; }
  .fxtick span { position:absolute; white-space:nowrap; line-height:22px; font-size:.82rem; font-weight:800; color:#fff; animation:fxTicker 2.6s linear both; }
  .fxtick b { background:#e0262c; padding:0 8px; margin-right:10px; position:relative; z-index:1; }
  /* 漫画風カットイン */
  .fxci .band::after { content:""; position:absolute; inset:0; pointer-events:none;
                       background:radial-gradient(circle,rgba(0,0,0,.32) 1.4px,transparent 1.6px) 0 0/7px 7px; }
  .fxci .row { z-index:1; }
  .fxci .bub { display:inline-block; margin-top:6px; background:#fff; color:#000; font-weight:900; font-size:1.45rem; padding:16px 30px;
               clip-path:polygon(0% 18%,9% 22%,6% 0%,20% 16%,30% 2%,38% 17%,52% 0%,58% 16%,72% 3%,76% 19%,92% 4%,89% 24%,100% 26%,93% 44%,100% 60%,90% 70%,
                                 98% 92%,80% 82%,72% 100%,60% 84%,48% 98%,38% 83%,24% 100%,20% 82%,4% 94%,9% 72%,0% 62%,6% 44%);
               filter:drop-shadow(0 0 0 #000); }
  .fxci .ono2 { right:6%; top:50%; margin-top:-48px; font-size:4.2rem; z-index:2; }
  .fxci.rainbow .ono2, .fxci.gold .ono2 { font-size:3.3rem; right:3%; margin-top:-70px; }
  /* PUSHボタンと分岐(ブラックアウト・ガセ・復活)、一覧の「?」保留 */
  @keyframes fxBlink { 0%,100% { opacity:1; } 50% { opacity:.25; } }
  @keyframes fxBlack { 0% { opacity:0; visibility:visible; } 8% { opacity:1; } 88% { opacity:1; } 100% { opacity:0; visibility:hidden; } }
  @keyframes fxTxt { 0% { opacity:0; transform:scale(.8); } 20% { opacity:1; transform:scale(1); } 80% { opacity:1; } 100% { opacity:0; } }
  @keyframes fxCrack { 0% { opacity:0; transform:scale(.1); } 15% { opacity:1; } 100% { opacity:0; transform:scale(3); } }
  @keyframes fxPushIn { 0% { opacity:0; visibility:hidden; transform:scale(.3); } 1% { visibility:visible; } 70% { opacity:1; transform:scale(1.15); }
                        100% { opacity:1; visibility:visible; transform:scale(1); } }
  @keyframes fxPushGlow { 0%,100% { box-shadow:0 0 0 6px #fff, 0 0 18px 6px rgba(255,59,59,.6); } 50% { box-shadow:0 0 0 6px #fff, 0 0 36px 14px rgba(255,59,59,1); } }
  @keyframes fxMyst { 0% { filter:hue-rotate(0deg); } 100% { filter:hue-rotate(360deg); } }
  .fxblink { animation:fxBlink .7s linear infinite !important; }
  .fxblack { position:fixed; inset:0; background:#000; z-index:99996; pointer-events:none; display:flex; align-items:center; justify-content:center;
             animation-name:fxBlack; animation-timing-function:linear; animation-fill-mode:both; }
  .fxblack span { position:absolute; color:#fff; font-weight:900; font-size:4rem; letter-spacing:.1em; }
  .fxblack .t1 { animation-name:fxTxt; animation-fill-mode:both; }
  .fxblack .t2 { font-size:5rem; color:#fff; -webkit-text-stroke:2px #e0262c; text-shadow:0 0 30px #ff3b3b;
                 animation:fxPop .3s ease-out both, fxShake .5s ease-in-out .3s infinite; animation-delay:inherit; }
  .fxblack .crack { position:absolute; width:300px; height:300px; border-radius:50%; background:radial-gradient(circle,#fff 0 20%,rgba(255,215,64,.6) 45%,transparent 70%);
                    animation:fxCrack .6s ease-out both; }
  .st-key-fxpush { display:flex; justify-content:center; padding:6px 0 14px; animation:fxPushIn .4s ease-out both; }
  .st-key-fxpush button { width:140px !important; height:140px; border-radius:50% !important; border:none !important; color:#fff !important;
                          background:radial-gradient(circle at 35% 28%,#ffb3a8 0 10%,#ff3b30 40%,#9e0d14 85%) !important; animation:fxPushGlow 1s ease-in-out infinite; }
  .st-key-fxpush button p { font-size:2rem !important; font-weight:900 !important; letter-spacing:.06em; text-shadow:0 2px 0 #5a0508; }
  .hb.myst { background:radial-gradient(circle at 35% 30%,#fff 0 10%,#a9b3c4 40%,#3a4250 90%); position:relative; animation:fxGlow 1.4s infinite;
             box-shadow:0 0 8px rgba(200,210,230,.6); }
  .hb.myst::after { content:"?"; position:absolute; inset:0; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:900;
                    font-size:.75em; text-shadow:0 1px 2px #000; }
  /* フェイク: ボタンが揺れて金に変わる / 文字ストックの次の1文字が点きかけて割れる */
  @keyframes fxTry { 0% { opacity:.4; transform:scale(1); } 25% { opacity:1; transform:scale(1.2); background:#ffe27a; color:#3b2600; }
                     45% { transform:translateX(-4px) rotate(-6deg); } 55% { transform:translateX(4px) rotate(6deg); }
                     70% { opacity:1; transform:scale(1.05); background:#ffe27a; color:#3b2600; } 100% { opacity:.4; transform:scale(.92); } }
  @keyframes fxBreak { 0% { opacity:0; transform:scale(2); } 100% { opacity:1; transform:scale(1); } }
  .fxstock span.try { position:relative; animation:fxTry 1s ease-out both; }
  .fxstock span.try i { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-style:normal;
                        color:#ff3b3b; font-size:3.4rem; text-shadow:0 0 6px #000; animation:fxBreak .2s ease-out both; }
  .fxsurge { position:absolute; font-size:1.5rem; right:3%; top:6px; }
  /* 漫画書体: 叫び・擬音は極太ゴシック、セリフはアンチック体 */
  .fxono, .fxw.big, .fxgo, .fxblack span, .fxstock span, .fxsteps .st, .fxci .nm, .st-key-fxpush button p {
    font-family:'Dela Gothic One','Hiragino Kaku Gothic StdN','Yu Gothic',sans-serif !important; font-weight:400 !important; font-style:normal; }
  .fxono { transform-origin:center; }
  .fxci .bub, .fxci .sub, .fxtick span { font-family:'Zen Antique','Hiragino Mincho ProN','Yu Mincho',serif !important; }
  .fxci .bub { font-size:1.6rem; }
  .fxflash { position:fixed; inset:0; background:#fff; pointer-events:none; z-index:99999; animation:fxFlash .9s ease-out both; }
  .fxwrap { overflow-x:clip; }
  /* スマホ(幅640px以下): はみ出し・重なりを防ぐため全体を縮める */
  @media (max-width:640px) {
    .fxturn { transform:scale(.72); }
    .fxturn .tono { left:150px !important; top:-8px !important; }
    .fxstock { gap:8px; }
    .fxstock span { width:58px; height:66px; font-size:2.1rem; }
    .fxsteps { gap:4px; }
    .fxsteps .st { flex:1 1 0; text-align:center; padding:3px 0; font-size:.6rem; letter-spacing:0; }
    .fxw.big { font-size:1.55rem; }
    .fxrays { width:520px; height:520px; margin:-260px 0 0 -260px; }
    .fxblack span { font-size:2.4rem; letter-spacing:.02em; white-space:nowrap; }
    .fxblack .t2 { font-size:2.9rem; }
    .fxblack .crack { width:220px; height:220px; }
    .fxci .band { height:150px; }
    .fxci .row { gap:12px; padding:0 4%; }
    .fxci .face { width:84px; height:104px; border-width:3px; }
    .fxci .nm { font-size:1.75rem; letter-spacing:.02em; white-space:nowrap; }
    .fxci .sub { font-size:.78rem; white-space:nowrap; }
    .fxci .bub { font-size:1.05rem; padding:10px 18px; white-space:nowrap; }
    .fxci .ono2, .fxci.rainbow .ono2, .fxci.gold .ono2 { font-size:2.1rem; right:4%; margin-top:-128px; }
    .fxgo { font-size:2rem; }
    .fxstage .sc .fxblink { font-size:1.9rem !important; }
    .st-key-fxpush button { width:120px !important; height:120px; }
    .st-key-fxpush button p { font-size:1.7rem !important; }
  }
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ データ
HFILE = "data/history.csv.gz"


def data_stamp():
    """成績ファイルの更新時刻。GitHub Actionsが毎朝データを更新したら、この値が変わる"""
    try:
        return int(os.path.getmtime(HFILE))
    except OSError:
        return 0


@st.cache_resource(show_spinner="学習データと特徴量を読み込み中…(データ更新時のみ)", max_entries=2)
def _load(stamp):
    E, mu, sd = ft.build_dataset()
    H = pd.read_csv(HFILE, dtype={"venue": str, "regno": str, "finish": str, "course": str})
    return E, mu, sd, H, ft.MOTOR_SD


def load_state():
    # build_dataset が features.MOTOR_SD を設定する。ファイル更新でモジュールが読み込み直されると、
    # キャッシュ済みの結果だけが残って MOTOR_SD が None に戻るので、毎回、設定し直す。
    # stamp(ファイルの更新時刻)を渡して、成績が更新されたら、キャッシュを作り直す(再起動不要)
    E, mu, sd, H, msd = _load(data_stamp())
    ft.MOTOR_SD = msd
    return E, mu, sd, H


@st.cache_data(ttl=900, show_spinner="番組表を取得中…")
def get_program(date_iso):
    day = dt.date.fromisoformat(date_iso)
    from pathlib import Path
    if not fetchmod.fetch_one("B", day):
        return None
    return parse_b(Path(f"data/raw/B{day:%y%m%d}.TXT"), date_iso)


@st.cache_data(show_spinner="予想を計算中…", max_entries=30)
def compute(date_iso, venue, before_json, stamp=0):
    E, mu, sd, H = load_state()
    prog = get_program(date_iso)
    bent, brace = prog
    before = {int(k): v for k, v in json.loads(before_json).items()}
    L = P.build_live(date_iso, venue, bent, brace, E, H[H.date < date_iso], mu, sd, before)
    with LOCK:
        for k in P.APP:
            P.APP[k] = []
        rr, pk = P.predict_venue(L, venue, date_iso)
        for race, d, pkim, p in rr:
            P.collect_app(venue, date_iso, race, d, pkim, p, P.mando_prob(venue, d, pkim, p), "", L)
        out = {k: pd.DataFrame(v) for k, v in P.APP.items()}
    # 念のため、この場(venue)のレースだけに絞る(rid は「場コード-レース番号」)
    for k, df in out.items():
        if "rid" in df.columns:
            out[k] = df[df.rid.astype(str).str.startswith(venue + "-")].reset_index(drop=True)
    return out, pk["trained_through"]


@st.cache_resource
def exh_store():
    """展示タイムの取り込み結果・手入力。ページを開き直しても残るよう、サーバー側に置く"""
    return {"before": {}, "manual": {}}


GAPS = [-0.08, -0.04, 0.0, 0.04, 0.08, 0.12]


@st.cache_data(show_spinner="確率の変動を計算中…", max_entries=40)
def sensitivity(date_iso, venue, race, before_json, stamp=0):
    """1艇だけ展示タイムを動かして(平均より g 秒速い)、その艇の1着率・3連対率がどう変わるかをモデルで計算する"""
    E, mu, sd, H = load_state()
    bent, brace = get_program(date_iso)
    before = {int(k): v for k, v in json.loads(before_json).items()}
    L = P.build_live(date_iso, venue, bent, brace, E, H[H.date < date_iso], mu, sd, before)
    L = L[L.race == race].sort_values("boat").reset_index(drop=True)
    t = L.exhibit_time.to_numpy(float)
    real = not np.isnan(t).any()
    base = t if real else np.full(6, 6.75)
    out = {}
    with LOCK:
        for k in range(6):
            for g in GAPS:
                tt = base.copy()
                tt[k] = np.delete(base, k).mean() - g * 6 / 5
                raw = -(tt - tt.mean())
                L2 = L.copy()
                L2["exhibit_time"] = tt
                L2["exh_d"] = (raw - float(mu["exh_d"])) / float(sd["exh_d"])
                rr, _ = P.predict_venue(L2, venue, date_iso)
                d = rr[0][1].set_index("boat")
                out[(k + 1, g)] = (float(d.loc[k + 1, "win_prob"]) * 100, float(d.loc[k + 1, "top3_prob"]) * 100)
    cur = [float(np.mean(t) - x) for x in t] if real else None
    return out, cur


def merged_before(date_iso, venue):
    store = exh_store()
    fetched = store["before"].get((date_iso, venue), {})
    manual = store["manual"].get((date_iso, venue), {})
    out = {}
    for race in set(fetched) | set(manual):
        d = {int(b["boat"]): dict(b) for b in fetched.get(race, [])}
        for boat, t in manual.get(race, {}).items():
            d.setdefault(int(boat), {"boat": int(boat)})["exhibit_time"] = t
        out[int(race)] = list(d.values())
    return json.dumps(out, sort_keys=True, default=str)


def fetch_exhibit(date_iso, venue, races):
    ymd = date_iso.replace("-", "")
    prog = get_program(date_iso)
    regs = {}
    for (v, r, b), x in (prog[0] if prog else {}).items():
        if v == venue:
            regs.setdefault(int(r), {})[int(b)] = str(x["regno"])
    got = P.get_before(venue, ymd, races, regs)
    exh_store()["before"].setdefault((date_iso, venue), {}).update({r: v for r, v in got.items() if v})
    n = sum(1 for v in got.values() if any(str(b.get("exhibit_time", "")).strip() not in ("", "nan") for b in v))
    return n, len(races)


# ------------------------------------------------------------------ 表示部品
def pie(df, key, title):
    d = df.sort_values(key).copy()
    d["label"] = [f"{int(b)}号艇 {p}%" for b, p in zip(d[key], d.prob)]
    colors = [BOAT[int(b) - 1] for b in d[key]]
    ch = alt.Chart(d).mark_arc(stroke="#8a8a8a", strokeWidth=1, outerRadius=95).encode(
        theta=alt.Theta("prob:Q", stack=True),
        color=alt.Color("label:N", scale=alt.Scale(domain=list(d.label), range=colors), legend=alt.Legend(title=title, orient="right")),
        order=alt.Order(f"{key}:Q"),
        tooltip=["label:N"]).properties(height=230)
    return ch.configure(background="transparent").configure_view(strokeWidth=0).configure_legend(labelColor="#e8edf5", titleColor="#9fb0c6", labelFontSize=12)


def kim_bar(r):
    segs = "".join(f'<span style="width:{max(float(r[f]), 0.5)}%;background:{c}"></span>' for _, f, c in KIM)
    leg = "".join(f'<span><i style="background:{c}"></i>{n} <b>{int(r[f])}</b>%</span>' for n, f, c in KIM)
    return f'<div class="seg">{segs}</div><div class="legend">{leg}</div>'


def combo_emoji(c):
    return " ".join(EMOJI[int(x) - 1] + x for x in c.split("-"))


def chip(n):
    n = int(n)
    return f'<span class="chip" style="background:{BOAT[n - 1]};color:{"#1a1a1a" if n in (1, 5) else "#fff"}">{n}</span>'


def combo_html(c):
    return "".join(chip(x) for x in str(c).split("-"))


def shade(v, mx):
    if v is None or pd.isna(v):
        return ""
    w = max(0, min(100, float(v) / mx * 100))
    return f"background:linear-gradient(90deg,rgba(34,211,238,.28) {w:.0f}%,transparent {w:.0f}%)"


def num(v, fmt="{:.0f}"):
    return "—" if v is None or pd.isna(v) else fmt.format(v)


# 調子(直近10走の平均着順)の5段階。平和島・多摩川 2023-11〜の約7.6万艇で、枠の差を除いた1着率が
# 絶好調1.50倍 / 好調1.26倍 / 普通1.02倍 / 不調0.75倍 / 絶不調0.50倍(本人のいつもとの比較より、着順そのもののほうがよく効く)
_EYE_DOT = '<circle cx="11.5" cy="13" r="1.8" fill="#2b2b2b"/><circle cx="20.5" cy="13" r="1.8" fill="#2b2b2b"/>'
_FACE = {   # 顔のパーツ(32×32)
    "絶好調": '<path d="M9 13.5q2.5-3.5 5 0M18 13.5q2.5-3.5 5 0" stroke="#2b2b2b" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
              '<path d="M9.5 17.5h13q-.5 7.5-6.5 7.5t-6.5-7.5z" fill="#3a1020"/><ellipse cx="16" cy="23" rx="3.2" ry="1.8" fill="#ff7a8a"/>',
    "好調": _EYE_DOT + '<path d="M10 18.5q6 6 12 0" stroke="#2b2b2b" stroke-width="1.9" fill="none" stroke-linecap="round"/>',
    "普通": _EYE_DOT + '<path d="M11 21h10" stroke="#2b2b2b" stroke-width="1.9" stroke-linecap="round"/>',
    "不調": _EYE_DOT + '<path d="M10.5 23q5.5-5 11 0" stroke="#2b2b2b" stroke-width="1.9" fill="none" stroke-linecap="round"/>',
    "絶不調": '<path d="M9 15q2.5 1.5 5 0M18 15q2.5 1.5 5 0M9.5 11.5l4-1.5M22.5 11.5l-4-1.5" stroke="#2b2b2b" stroke-width="1.7" fill="none" stroke-linecap="round"/>'
              '<path d="M10.5 24.5q5.5-7 11 0z" fill="#2a1838"/>',
}
FORM5 = [(2.5, "絶好調", "#ff8ad8", "#d63fa8"), (3.0, "好調", "#ff9a9a", "#e5484d"), (3.7, "普通", "#ffe27a", "#e0a800"),
         (4.3, "不調", "#9fd4ff", "#3d8fd6"), (9.9, "絶不調", "#c8a8f0", "#7a52b8")]   # (上限, 名前, 明るい色, 濃い色)


def face_svg(lab, light, dark, size=30):
    gid = "fg" + light.lstrip("#")
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 32 32" style="vertical-align:middle">'
            f'<defs><radialGradient id="{gid}" cx="38%" cy="32%" r="70%"><stop offset="0" stop-color="#fff" stop-opacity=".9"/>'
            f'<stop offset=".35" stop-color="{light}"/><stop offset="1" stop-color="{dark}"/></radialGradient></defs>'
            f'<circle cx="16" cy="16" r="14.5" fill="url(#{gid})"/>{_FACE[lab]}</svg>')


def form_cell(f10):
    """直近10走の平均着順 -> 調子の顔アイコン(5段階)"""
    if f10 is None or pd.isna(f10):
        return ("—", "", "")
    for hi, lab, light, col in FORM5:
        if float(f10) <= hi:
            return (f'{face_svg(lab, light, col)} <span style="color:{col};font-weight:700">{lab}</span>'
                    f'<br><span style="font-size:.7rem;color:#8b97a8">平均{float(f10):.2f}着</span>', "l", "")
    return ("—", "", "")


# ---- 熱い条件の演出 ----
# 平和島・多摩川 2023-11〜2026-12 の約13,500レースで決めた条件と、そのときの1着率(%)。展示タイムが6艇そろったレースだけ判定する。
# 1号艇  虹: 全国勝率1位 + 展示1位 + 平均ST1位 + 他にA1がいない(87%) / 赤: A1級 + 展示1位 + 平均STが2〜4号艇より速い(75%)
#        青: 全国勝率1位 + 展示1〜2位(68%)   (上の段階に当てはまるときは上の段階)
# 2〜6号艇 赤: 全国勝率1位 + 1号艇より展示0.1秒以上速い
#          青: 絶好調(直近10走2.5着以内) + 展示1位、または 2号艇が一周1位で2位に0.4秒以上差(多摩川)
# 見た目はパチンコの「信頼度の色」に合わせ、条件ごとの1着率で色を決める(青<緑<赤<金<虹)。虹は確定ではなく、1着率85%以上
FX_RATE = {1: {"rainbow": 87, "red": 75, "blue": 68}, 2: {"red": 46, "blue": 27}, 3: {"red": 47, "blue": 30},
           4: {"red": 39, "blue": 26}, 5: {"red": 27, "blue": 21}, 6: {"red": 16, "blue": 12}}
FX_COLORS = [(85, "rainbow", "超激アツ", 5), (70, "gold", "激アツ", 5), (40, "red", "熱", 4), (25, "green", "好機", 3), (0, "blue", "チャンス", 2)]


def fx_color(rate):
    """1着率(%) -> (色, 文字, ステップ数)"""
    for lo, col, word, step in FX_COLORS:
        if rate >= lo:
            return col, word, step
FX_BASE = {1: 49, 2: 16, 3: 14, 4: 11, 5: 7, 6: 3}   # 普段の1着率(%)
FX_WHY = {(1, "rainbow"): "全国勝率1位・展示1位・平均ST1位・他にA1なし", (1, "red"): "A1級・展示1位・平均STが2〜4号艇より速い",
          (1, "blue"): "全国勝率1位・展示1〜2位", "red": "全国勝率1位・1号艇より展示0.1秒以上速い", "blue": "絶好調・展示1位", "lap": "一周タイムが断トツ(2位に0.4秒以上差)"}


def hot_eval(bb, nat):
    """bb: 1レース6艇(B の行)、nat: 艇 -> 全国勝率。戻り値: [(艇, 1着率%, 理由)] を1着率の高い順に。展示が6艇そろわなければ空"""
    if len(bb) != 6:
        return []
    x = bb.set_index(bb.boat.astype(int))
    ex = pd.to_numeric(x.exhibit, errors="coerce")
    if ex.isna().any():
        return []
    nw = pd.Series({b: pd.to_numeric(nat.get(b), errors="coerce") for b in range(1, 7)})
    stv = pd.to_numeric(x.get("f20_st"), errors="coerce") if "f20_st" in x.columns else pd.Series(np.nan, index=x.index)
    f10 = pd.to_numeric(x.get("f10"), errors="coerce") if "f10" in x.columns else pd.Series(np.nan, index=x.index)
    lap = pd.to_numeric(x.get("lap"), errors="coerce") if "lap" in x.columns else pd.Series(np.nan, index=x.index)
    cls = x["class"].astype(str)
    nat1 = lambda b: pd.notna(nw[b]) and nw[b] >= nw.max()
    out = []
    # 1号艇
    if nat1(1) and ex[1] <= ex.min() and pd.notna(stv[1]) and stv[1] <= stv.min() and not (cls.drop(1) == "A1").any():
        out.append((1, "rainbow", FX_WHY[(1, "rainbow")]))
    elif cls[1] == "A1" and ex[1] <= ex.min() and pd.notna(stv[1]) and stv[[2, 3, 4]].notna().all() and stv[1] < stv[[2, 3, 4]].min():
        out.append((1, "red", FX_WHY[(1, "red")]))
    elif nat1(1) and (ex < ex[1]).sum() <= 1:
        out.append((1, "blue", FX_WHY[(1, "blue")]))
    # 2〜6号艇
    lap_ok = lap.notna().sum() == 6
    lap_gap = (np.sort(lap.values)[1] - np.sort(lap.values)[0]) if lap_ok else np.nan
    for b in range(2, 7):
        if nat1(b) and ex[1] - ex[b] >= 0.1 - 1e-9:
            out.append((b, "red", FX_WHY["red"]))
        elif pd.notna(f10[b]) and f10[b] <= 2.5 and ex[b] <= ex.min():
            out.append((b, "blue", FX_WHY["blue"]))
        elif b == 2 and lap_ok and lap[2] <= lap.min() and lap_gap >= 0.4:
            out.append((b, "blue", FX_WHY["lap"]))
    out = [(b, FX_RATE[b][t], why) for b, t, why in out]
    return sorted(out, key=lambda t: (-t[1], t[0]))


def fx_ball(col, title="", size=18):
    """保留玉。col: blue/green/red/gold/rainbow、None なら通常(白)、"pre" なら展示前(点線)"""
    cls = col or "white"
    fs = f";font-size:{size * .9:.0f}px" if cls == "myst" else ""
    return f'<span class="hb {cls}" title="{title}" style="width:{size}px;height:{size}px{fs}"></span>'


def fx_badge(b, rate):
    col, word, _ = fx_color(rate)
    return f'<span class="fxb {col}">{fx_ball(col, size=14)}<span class="fxw {col}">{word}</span> {b}号艇 {rate}%</span>'


FX_SAY = {"blue": "いくぞ!", "green": "チャンスだ!", "red": "ここで決める!", "gold": "もらった!", "rainbow": "負ける気がしない!!"}
FX_ONO = {"blue": "ザッ!", "green": "ザザッ!", "red": "ドドドッ!!", "gold": "ドドドドッ!!", "rainbow": "ゴゴゴゴゴ!!"}   # カットインの擬音
FX_CI_SEC = 1.7   # 全画面カットインの長さ(秒)。CSS の .fxci と合わせる


def fx_cutin(b, rate, name="", regno="", delay=0.0):
    """全画面カットイン: 選手の写真・名前・セリフが斜めの帯で横切る"""
    col = fx_color(rate)[0]
    img = (f'<img src="https://www.boatrace.jp/racerphoto/{regno}.jpg" alt="" onerror="this.style.display=\'none\'">'
           if SHOW_PHOTO and str(regno).isdigit() else "")
    big = f'<span style="position:absolute;font-size:5rem;font-weight:900;color:{"#1a1a1a" if b in (1, 5) else "#fff"}">{b}</span>'   # 写真がないときは艇番
    face = (f'<div class="face" style="animation-delay:{delay:.2f}s;background:{BOAT[b - 1]};position:relative">{big}'
            f'{img.replace("<img ", "<img style=" + chr(34) + "position:relative" + chr(34) + " ")}</div>')
    d = f"animation-delay:{delay:.2f}s"
    return (f'<div class="fxci {col}" style="{d}"><div class="band" style="{d}"><div class="row">{face}'
            f'<div><div class="sub">{b}号艇　1着率 {rate}%</div><div class="nm">{name}</div><div class="bub">{FX_SAY[col]}</div></div>'
            f'</div><span class="fxono ono2" style="animation-delay:{delay + .25:.2f}s">{FX_ONO[col]}</span></div></div>')


def fx_banner(b, rate, why, name="", delay=0.0, cut=0.0):
    """ステップアップ予告 → (全画面カットイン) → パネル の順に出る演出。delay: 開始を遅らせる秒数、cut: カットインに使う秒数"""
    col, word, step = fx_color(rate)
    steps = "".join(f'<span class="st{" " + col if i == step else ""}" style="animation-delay:{delay + i * .35:.2f}s">STEP{i}</span>'
                    for i in range(1, step + 1))
    t_cut = delay + step * .35 + .25 + cut
    flash = f'<div class="fxflash" style="animation-delay:{t_cut - cut:.2f}s"></div>' if col == "rainbow" else ""   # 光ってからカットイン
    rays = f'<div class="fxrays" style="animation-delay:{t_cut:.2f}s"></div>' if col == "rainbow" else ""
    return (f'<div class="fxseq">{flash}<div class="fxsteps">{steps}</div><div class="fxwrap">{rays}'
            f'<div class="fxcut {col}" style="animation-delay:{t_cut:.2f}s"><div class="in">'
            f'<b class="fxw {col} big">{word}!!</b>　{chip(b)} <b style="font-size:1.1rem">{b}号艇 {name}</b>'
            f'<br><span style="font-size:.85rem">1着率 <b style="font-size:1.3rem">{rate}%</b>(普段 {FX_BASE[b]}%)　条件: {why}</span>'
            f'</div></div></div></div>')


FX_STOCK = {"blue": 1, "green": 2, "red": 3, "gold": 4, "rainbow": 4}   # 文字ストックで点く文字の数
FX_GLOW = {"blue": "#38aaff", "green": "#22c55e", "red": "#ff3b3b", "gold": "#ffc400", "rainbow": "#ffffff"}


# 予告とフェイクの出やすさ(熱さごと)。低い色でも出るのでフェイクになる。値はレースごとに固定の乱数で決める
FX_ODDS = {            # 青    緑    赤    金    虹
    "surge":  dict(blue=.10, green=.20, red=.35, gold=.60, rainbow=.85),   # スリットで1艇だけ飛び出す
    "clock":  dict(blue=.05, green=.10, red=.20, gold=.50, rainbow=.70),   # 大時計の縁が金に光る
    "button": dict(blue=.03, green=.08, red=.20, gold=.60, rainbow=1.0),   # PUSHボタンが金
    "black":  dict(blue=.10, green=.20, red=.40, gold=1.0, rainbow=1.0),   # PUSH後のブラックアウト(青・緑はガセ)
    "try":    dict(blue=.30, green=.30, red=.40, gold=0.0, rainbow=0.0),   # 文字ストックの次の1文字が点きかけて割れる
}


def fx_plan(col, seed):
    """このレースで出す予告・フェイクを決める(同じレースなら毎回同じ)"""
    rnd = np.random.default_rng(seed)
    return {k: bool(rnd.random() < v[col]) for k, v in FX_ODDS.items()}


def fx_stage(hot, stv, names=None, plan=None):
    """PUSH前の開幕ステージ(大時計 → スリット → 1マーク → ボタンを押せ)。熱さ(色)はまだ見せない。
    hot: hot_eval の結果、stv: 艇 -> 平均ST、names: 艇 -> 選手名。戻り値: (html, PUSHボタンを出す秒)"""
    b0 = hot[0][0]
    name0 = (names or {}).get(b0, "")
    T1, T2, T3 = 1.5, 1.3, 1.5   # 大時計・スリット・1マークの場面の長さ
    W = "#ffffff"                # PUSH前は、どの艇も白く光らせるだけ
    plan = plan or {}
    # 1) 大時計: 針が1周して START
    ticks = "".join(f'<div class="tk" style="transform:rotate({a}deg)"></div>' for a in range(0, 360, 30))
    clock = (f'<div class="sc" style="animation-duration:{T1}s"><div class="fxclock{' gold' if plan.get('clock') else ''}">{ticks}<div class="hd"></div><div class="ctr"></div></div>'
             f'<div class="fxgo" style="animation-delay:1.1s">START!</div><span class="lbl">大時計</span></div>')
    # 2) スリット: 平均STが速い艇ほど前。熱い艇は光ってさらに前へ
    sv = pd.Series({b: stv.get(b) for b in range(1, 7)}, dtype=float)
    sv = sv.fillna(sv.mean() if sv.notna().any() else .17)
    hotb = {b for b, _, _ in hot}
    boats = []
    for b in range(1, 7):
        left = 72 - 6 - min(max((sv[b] - sv.min()) * 260, 0), 24) + (5 if b in hotb else 0)   # 舳先がスリットの線のあたりに来る位置(%)
        if b == b0 and plan.get("surge"):   # 飛び出し予告: 1艇だけ大きく前へ
            left = 72 + 4
        glow = f";box-shadow:0 0 12px 4px {W}" if b in hotb else ""
        boats.append(f'<div class="bt" style="top:{(b - 1) * 20}px;left:{left:.1f}%;background:{BOAT[b - 1]};'
                     f'color:{"#1a1a1a" if b in (1, 5) else "#fff"};animation-delay:{T1 + .1 + (b - 1) * .03:.2f}s{glow}">{b}</div>')
    fast = int(sv.idxmin())
    tick = (f'<div class="fxtick" style="animation:fxScene {T2 + T3:.2f}s linear {T1}s both"><span style="animation-delay:{T1 + .1:.2f}s;animation-duration:{T2 + T3:.2f}s"><b>実況</b>'
            f'スタートしました! {fast}号艇が好スタート! {b0}号艇 {name0}、{"インから先マイ!" if b0 == 1 else "一気に攻める!"}</span></div>')
    surge = (f'<span class="fxono fxsurge" style="animation-delay:{T1 + .7:.2f}s">{b0}号艇 伸びる!!</span>' if plan.get("surge") else "")
    slit = (f'<div class="sc fxwater" style="animation:fxScene {T2}s linear {T1}s both, fxWave 1.2s linear infinite"><div class="fxslit"><div class="ln"></div>{"".join(boats)}</div>'
            f'{surge}<span class="lbl">スリット</span></div>')
    # 3) 1マーク: 上から見た旋回。熱い艇が水しぶきを上げて全速ターン
    tb = T1 + T2
    sprays = "".join(f'<div class="sp" style="opacity:{1 - k * .1:.2f};animation-delay:{tb + .15 + k * .035:.3f}s"><i style="animation-delay:{k * .07:.2f}s"></i></div>' for k in range(1, 9))
    turn = (f'<div class="sc fxwater" style="animation:fxScene {T3}s linear {tb:.2f}s both, fxWave 1.2s linear infinite"><div class="fxturn"><div class="mk"></div>{sprays}'
            f'<div class="bo" style="background:{BOAT[b0 - 1]};box-shadow:0 0 12px 4px {W};animation-delay:{tb + .15:.2f}s"></div>'
            f'<span class="fxono tono" style="left:300px;top:6px;font-size:1.9rem;animation-delay:{tb + .7:.2f}s">{"全速ターン!!" if b0 == 1 else "まくった!!" if b0 >= 3 else "差した!!"}</span>'
            f'</div><span class="lbl">1周1マーク</span></div>')
    # 4) ボタンを押せ(このあと PUSH ボタンが出る)
    t4 = T1 + T2 + T3
    push = (f'<div class="sc stay" style="animation-delay:{t4:.2f}s"><span class="fxono fxblink" style="position:static;font-size:2.4rem">ボタンを押せ!!</span>'
            f'<span class="lbl">？？？</span></div>')
    return f'<div class="fxstage">{clock}{slit}{turn}{push}{tick}</div>', t4 + .2


def fx_stock(b0, col, delay=0.0, fail=False):
    """文字ストック: 熱いほど多く点く。全部そろえば金/虹。fail: 次の1文字が点きかけて割れる(フェイク)。戻り値: (html, 長さ秒)"""
    word = "逃げ切り" if b0 == 1 else "一着奪取"
    n_on = FX_STOCK[col]
    fail = fail and n_on < 4

    def one(i, c):
        if i < n_on:
            return f'<span class="on" style="animation-delay:{delay + .25 + i * .35:.2f}s">{c}</span>'
        if fail and i == n_on:
            t = delay + .25 + n_on * .35 + .2
            return f'<span class="try" style="animation-delay:{t:.2f}s">{c}<i style="animation-delay:{t + .7:.2f}s">×</i></span>'
        return f'<span>{c}</span>'
    chars = "".join(one(i, c) for i, c in enumerate(word))
    return (f'<div class="fxstage" style="height:120px"><div class="sc stay" style="animation-delay:{delay:.2f}s">'
            f'<div class="fxstock {col if col in ("red", "gold", "rainbow") else ""}">{chars}</div>'
            f'<span class="lbl">文字ストック {n_on}/4</span></div></div>'), .25 + n_on * .35 + .3 + (1.1 if fail else 0)


def fx_branch(col, plan):
    """PUSH後の分岐。ブラックアウトは FX_ODDS["black"] の割合(青・緑で出たらガセ)。虹はブラックアウト → ガセ → 復活。
    戻り値: (html, 長さ秒, 分岐名)"""
    if not plan.get("black"):
        return "", 0.0, "そのまま"
    if col != "rainbow":
        return ('<div class="fxblack" style="animation-duration:1.3s"><span class="t1" style="animation-duration:1.3s">!?</span></div>'), 1.3, "ブラックアウト"
    return ('<div class="fxblack" style="animation-duration:2.6s">'
            '<span class="t1" style="animation-duration:1.3s">……</span>'
            '<span class="t2" style="animation-delay:1.3s">まだだッ!!</span>'
            '<div class="crack" style="animation-delay:1.3s"></div></div>'), 2.6, "ガセ→復活"


def fx_confetti(delay=0.0, n=90):
    """虹色の紙吹雪と金のコインが降る(1回だけ)。st.balloons の代わり"""
    rnd = np.random.default_rng(7)
    gold = "linear-gradient(135deg,#fff6c0,#ffd54a 40%,#b8860b 70%,#ffe58a)"
    kinds = [(gold, "2px", 9, 15), (gold, "2px", 7, 12), ("#fff", "2px", 7, 11), ("#ff3b3b", "2px", 7, 11), ("#2bb7ff", "2px", 7, 11), ("#3ddc84", "2px", 7, 11), ("#b45cff", "2px", 7, 11),
             ("radial-gradient(circle at 35% 30%,#fff 0 12%,#ffd54a 40%,#a87400)", "50%", 15, 15)]   # 最後はコイン
    out = []
    for _ in range(n):
        bg, rad, w, h = kinds[rnd.integers(len(kinds))]
        out.append(f'<i class="k{rnd.integers(4)}" style="left:{rnd.uniform(0, 100):.1f}%;width:{w}px;height:{h}px;'
                   f'animation-duration:{rnd.uniform(2.4, 4.2):.2f}s;animation-delay:{delay + rnd.uniform(0, 1.6):.2f}s">'
                   f'<b style="background:{bg};border-radius:{rad};animation-duration:{rnd.uniform(.4, 1.1):.2f}s"></b></i>')
    return f'<div class="fxconf">{"".join(out)}</div>'


def kata(mx):
    """本命の1着確率(%)から、レースの型: 明確(55%以上) / 中間 / 混戦(35%未満)"""
    if mx >= 55:
        return "明確", "color:#3fb950;font-weight:700"
    if mx < 35:
        return "混戦", "color:#f0b429;font-weight:700"
    return "中間", ""


def html_table(heads, rows):
    """heads: [(ラベル, 左寄せか)]、rows: [[(html, class, style), ...]]。1行の文字列にして返す(markdownに崩されないため)"""
    th = "".join(f'<th class="{"l" if l else ""}">{h}</th>' for h, l in heads)
    body = "".join("<tr>" + "".join(f'<td class="{c}" style="{s}">{h}</td>' for h, c, s in row) + "</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


# ------------------------------------------------------------------ 選手のデータ
VNAME = {"01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川", "06": "浜名湖", "07": "蒲郡", "08": "常滑", "09": "津",
         "10": "三国", "11": "びわこ", "12": "住之江", "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島", "17": "宮島", "18": "徳山",
         "19": "下関", "20": "若松", "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村"}


def _read_data(name, **kw):
    """クラウドでは圧縮(.csv.gz)、手元では.csv。どちらでも読めるようにする"""
    p = f"data/{name}.csv.gz"
    if not os.path.exists(p):
        p = f"data/{name}.csv"
    return pd.read_csv(p, **kw)


@st.cache_data(max_entries=1, show_spinner=False)
def racer_index(stamp):
    """選手の一覧(平和島・多摩川に出走した選手): 登番・名前・級・最後の出走日"""
    X = E.sort_values("date").drop_duplicates("regno", keep="last")[["regno", "name", "class", "date"]]
    return X.sort_values("name").reset_index(drop=True)


@st.cache_data(max_entries=80, show_spinner=False)
def racer_rows(regno, stamp):
    """その選手の全国の出走(history)。着順・ST・進入コースを数値にしておく"""
    h = H[H.regno == regno].copy()
    h["fin"] = pd.to_numeric(h.finish, errors="coerce")
    h.loc[~h.fin.between(1, 6), "fin"] = np.nan
    h["st"] = pd.to_numeric(h.start_time, errors="coerce")
    h.loc[~h.st.between(0, 0.4), "st"] = np.nan          # F・L・異常値は平均に入れない
    h["c"] = pd.to_numeric(h.course, errors="coerce")
    return h.sort_values(["date", "race"]).reset_index(drop=True)


RT_GROUPS = [("1コース", 0), ("2コース", 1), ("3・4コース", 2), ("5・6コース", 3)]   # ratings.GROUP と同じ分け方


@st.cache_data(max_entries=1, show_spinner=False)
def rating_rank(stamp):
    """自作レーティング(ratings.py)での全国順位。対象は現役(最終出走から180日以内・50走以上)。
    総合 = 総合力R、コース別 = R + コース別の得手不得手Rc"""
    import pickle
    import ratings
    s = pickle.load(open(ratings.STATE_FILE, "rb"))
    regs = pd.Series(s["regs"])                      # regno -> 行番号
    d = pd.DataFrame({"regno": regs.index.astype(str)}, index=regs.to_numpy()).sort_index()
    d["R"] = s["R"][d.index]
    for nm_, g in RT_GROUPS:
        d[nm_] = s["R"][d.index] + s["Rc"][d.index, g]
        d["rc_" + nm_] = s["Rc"][d.index, g]          # コース別の得手不得手(総合力との差)
    h = H[H.finish.str.fullmatch(r"0[1-6]", na=False)]
    last, n = h.groupby("regno").date.max(), h.groupby("regno").size()
    cut = (pd.to_datetime(h.date.max()) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    d = d[(d.regno.map(last).fillna("") >= cut) & (d.regno.map(n).fillna(0) >= 50)].copy()
    for c in ["R"] + [nm_ for nm_, _ in RT_GROUPS]:
        d[c + "_rk"] = d[c].rank(ascending=False, method="min").astype(int)
        # 0〜100点: 全国の現役の中での位置(1位=100、真ん中=50、最下位=0)
        d[c + "_sc"] = (100 * (len(d) - d[c + "_rk"]) / max(len(d) - 1, 1)).round(1)
    return d.set_index("regno"), len(d)


# 点数(0〜100)の7段階。(下限, 表示, 色)
TIERS = [(97, "S+", "#ffd700"), (90, "S", "#ffc61a"), (75, "A", "#ff5fa8"), (55, "B", "#ff4040"),
         (35, "C", "#ff9a1f"), (15, "D", "#f7dc2a"), (-1, "E", "#8fd14f")]
# 能力ランク風のグラデーション(上が明るく、下が濃い)。S+ は虹色
TIER_BG = {"S+": "linear-gradient(90deg,#ff4b4b,#ffa53b,#ffe53b,#4cd964,#3bc9ff,#5b6cff,#c55bff)",
           "S": "linear-gradient(180deg,#fff27a,#ffc61a 55%,#e89a00)",
           "A": "linear-gradient(180deg,#ffb3d6,#ff5fa8 55%,#e0307f)",
           "B": "linear-gradient(180deg,#ff9a9a,#ff4040 55%,#c81e1e)",
           "C": "linear-gradient(180deg,#ffd08a,#ff9a1f 55%,#e07000)",
           "D": "linear-gradient(180deg,#fff7a8,#f7dc2a 55%,#d4b400)",
           "E": "linear-gradient(180deg,#d4f5a8,#8fd14f 55%,#5aa52a)"}
_OUTLINE = "-1px -1px 0 #222,1px -1px 0 #222,-1px 1px 0 #222,1px 1px 0 #222,0 2px 2px rgba(0,0,0,.5)"


def tier(sc):
    return next((lab, col) for lo, lab, col in TIERS if sc >= lo)


def tier_badge(sc, big=False):
    lab, _ = tier(sc)
    glow = ";box-shadow:0 0 8px rgba(255,255,255,.7)" if lab == "S+" else ""
    fs = "1.15rem" if big else ".8rem"
    return (f'<span style="display:inline-block;min-width:1.9em;text-align:center;padding:0 6px;border-radius:6px;border:1.5px solid #222;'
            f'font-weight:900;font-style:italic;font-size:{fs};background:{TIER_BG[lab]};color:#fff;text-shadow:{_OUTLINE}{glow}">{lab}</span>')


# レーティング(走る前・コース別の得手不得手と当地適性込み)と成績の関係。全国、2026-01-01〜2026-11-18、292,716走。
# コースごとに、そのコースを走った選手を、レーティングで20%ずつ5段階に分けた。cuts はその区切りの値
RT_TABLE = dict(period="2026年1月〜11月の全国 約29万走",
                cuts=[[-0.286, 0.342, 0.857, 1.442], [-0.501, 0.097, 0.609, 1.173], [-0.522, 0.074, 0.586, 1.152],
                      [-0.567, 0.044, 0.571, 1.156], [-0.655, -0.027, 0.504, 1.119], [-0.896, -0.214, 0.379, 1.019]],
                t3=[[64.0, 79.1, 85.9, 90.1, 92.3], [38.8, 52.4, 60.9, 67.7, 70.8], [36.3, 48.0, 58.4, 64.9, 69.2],
                    [26.6, 40.8, 49.6, 56.9, 63.6], [19.7, 30.7, 38.7, 46.8, 54.6], [6.9, 13.4, 22.0, 29.8, 38.2]],
                win=[[31.9, 47.7, 58.4, 66.9, 75.0], [5.0, 10.3, 14.1, 17.4, 20.9], [5.4, 9.0, 12.6, 17.4, 20.9],
                     [4.3, 7.4, 10.0, 13.4, 16.9], [2.1, 3.7, 5.4, 7.9, 11.6], [0.5, 1.0, 1.5, 2.4, 4.3]])
RT_BANDS = ["下位20%", "20〜40%", "40〜60%", "60〜80%", "上位20%"]
RT_CGROUP = [0, 1, 2, 2, 3, 3]          # コース → RT_GROUPS の番号


def rating_course_tables(r):
    """r: rating_rank の1行(None なら、ハイライトなし)。コース別×5段階の3連対率・1着率の表。この選手の段階を黄色で示す"""
    band = []
    for c in range(6):
        if r is None:
            band.append(-1)
        else:
            v = r[RT_GROUPS[RT_CGROUP[c]][0]]
            band.append(int(np.searchsorted(RT_TABLE["cuts"][c], v, side="right")))
    heads = [("コース", True)] + [(b, False) for b in RT_BANDS]
    out = []
    for key, title in (("t3", "3連対率(%)"), ("win", "1着率(%)")):
        rows = [[(f"{c + 1}コース", "l", "")] + [(f"{v:.1f}", "hot" if band[c] == i else "", "") for i, v in enumerate(RT_TABLE[key][c])]
                for c in range(6)]
        out.append((title, html_table(heads, rows)))
    return out


def rc_label(v):
    """コース別の得手不得手の表示。±0.05未満は、ほぼ平均並み"""
    return f"得意 {v:+.2f}" if v >= 0.05 else (f"苦手 {v:+.2f}" if v <= -0.05 else f"並み {v:+.2f}")


def rc_style(v):
    return "color:#3fb950;font-weight:700" if v >= 0.05 else ("color:#f0b429;font-weight:700" if v <= -0.05 else "color:#8b97a8")


def rating_card(regno):
    try:
        d, tot = rating_rank(data_stamp())
    except Exception:  # noqa: BLE001
        return
    if regno not in d.index:
        st.caption("レーティング順位: 対象外(直近180日に出走がない、または全国50走未満)")
        return
    r = d.loc[regno]
    top = lambda k: f"上位 {max(1, int(np.ceil(k / tot * 100)))}%"
    cells = "".join(f'<div style="text-align:center;padding:4px 10px"><div style="font-size:.72rem;color:#8b97a8">{nm_}</div>'
                    f'<div style="font-weight:700;font-size:1.05rem">{tier_badge(r[nm_ + "_sc"])} {r[nm_ + "_sc"]:.1f}点</div><div style="font-size:.7rem;color:#8b97a8">{int(r[nm_ + "_rk"])}位 / {r[nm_]:+.2f}</div>'
                    f'<div style="font-size:.72rem;{rc_style(r["rc_" + nm_])}">{rc_label(r["rc_" + nm_])}</div></div>'
                    for nm_, _ in RT_GROUPS)
    st.markdown(f'<div class="card"><h4>レーティング(全国の現役 {tot}人中)</h4>'
                f'<div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap">{tier_badge(r.R_sc, True)}<span style="font-size:1.6rem;font-weight:800;color:#22d3ee">{r.R_sc:.1f}点</span>'
                f'<span style="font-size:.85rem;color:#a9bddb">{int(r.R_rk)}位({top(int(r.R_rk))})　総合力 {r.R:+.2f}</span></div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:6px">{cells}</div></div>', unsafe_allow_html=True)
    fold_note("点数は、全国の現役選手の中での位置(1位=100点、真ん中=50点、最下位=0点。80点なら上位20%)。"
         "ランク: S+ 97点以上(上位3%) / S 90〜 / A 75〜 / B 55〜 / C 35〜 / D 15〜 / E 15点未満。",
         "もとの数値は、全国24場の全走から計算した強さ(平均0。+1で、おおよそ上位16%)。コース別は、総合力にそのコースの得手不得手を足したもの。"
         "得意・苦手は、そのコースの得手不得手(総合力との差。緑は得意、黄色は苦手、±0.05未満は並み)。走数が少ない選手は、実力より低めに出やすい。",
         label="レーティングの説明")
    with st.expander("レーティングと3連対率・1着率の関係(コース別・20%ごと)"):
        for title, tbl in rating_course_tables(r):
            st.markdown(f"**{title}**")
            st.markdown(tbl, unsafe_allow_html=True)
        st.caption(f"{RT_TABLE['period']}。コースごとに、そのコースを走った選手を、走る前のレーティングで20%ずつ5段階に分けたときの成績。"
                   "黄色は、この選手が今そのコースを走ったときに入る段階(コース別の強さで判定。当地適性は含めない)。")


PT = {1: 10, 2: 8, 3: 6, 4: 4, 5: 2, 6: 1}      # 予選の得点(着順ごと)


@st.cache_data(max_entries=1, show_spinner=False)
def all_series(stamp):
    """平和島・多摩川での、全選手の開催(同じ場に連続して出走した期間。間が2日以内)ごとの、予選の成績と、準優勝戦・優勝戦に進んだか"""
    R = _read_data("races", dtype={"venue": str}, usecols=["date", "venue", "race", "title"])
    En = _read_data("entries", dtype={"venue": str, "regno": str, "finish": str}, usecols=["date", "venue", "race", "regno", "finish"])
    e = En.merge(R, on=["date", "venue", "race"], how="left")
    e["d"] = pd.to_datetime(e.date)
    e["fin"] = pd.to_numeric(e.finish, errors="coerce")
    e["title"] = e.title.fillna("")
    e = e.sort_values(["regno", "venue", "d"]).reset_index(drop=True)
    gap = e.groupby(["regno", "venue"]).d.diff().dt.days
    e["sid"] = ((gap.isna()) | (gap > 2)).groupby([e.regno, e.venue]).cumsum()
    yo = e.title.str.contains("予選") & e.fin.notna()
    e["y"] = yo.astype(int)
    e["yfin"] = e.fin.where(yo)
    e["ypt"] = e.fin.map(PT).where(yo)
    e["adv"] = e.title.isin(["準優勝戦", "優勝戦"]).astype(int)
    S = e.groupby(["regno", "venue", "sid"]).agg(start=("d", "min"), n=("y", "sum"), avg=("yfin", "mean"), ptsum=("ypt", "sum"), advance=("adv", "max")).reset_index()
    S["rate"] = np.where(S.n > 0, S.ptsum / S.n.where(S.n > 0, 1), np.nan)
    S["advance"] = S.advance.astype(bool)
    semi = R[R.title == "準優勝戦"].assign(d=lambda x: pd.to_datetime(x.date))
    elig = np.zeros(len(S), dtype=bool)
    for v, g in semi.groupby("venue"):
        arr = np.sort(g.d.values)
        m = (S.venue == v).to_numpy()
        s0 = S.start.values[m]
        i = np.searchsorted(arr, s0)
        ok = i < len(arr)
        near = np.where(ok, arr[np.minimum(i, len(arr) - 1)] <= s0 + np.timedelta64(7, "D"), False)
        elig[m] = near
    S["elig"] = elig
    return S


def racer_series(regno, stamp):
    S = all_series(stamp)
    return S[S.regno == regno].sort_values("start", ascending=False).reset_index(drop=True)


@st.cache_data(max_entries=1, show_spinner=False)
def yosen_border(stamp):
    """予選の得点率ごとの、準優勝戦に進んだ割合(平和島・多摩川、準優勝戦がある開催。予選を4走以上した選手)"""
    S = all_series(stamp)
    S = S[S.elig & (S.n >= 4)]
    bins = [0, 5.0, 5.5, 6.0, 6.5, 7.0, 11]
    lab = ["5.0未満", "5.0〜5.5", "5.5〜6.0", "6.0〜6.5", "6.5〜7.0", "7.0以上"]
    S = S.assign(b=pd.cut(S.rate, bins, labels=lab, right=False))
    t = S.groupby(["venue", "b"], observed=False).advance.agg(["size", "mean"]).reset_index()
    return t, lab


@st.cache_data(max_entries=1, show_spinner=False)
def kim_table(stamp):
    K = _read_data("kimarite", dtype={"venue": str}, usecols=["date", "venue", "race", "kimarite"])
    K["race"] = pd.to_numeric(K.race, errors="coerce")
    K["kimarite"] = K.kimarite.fillna("")
    return K.drop_duplicates(["date", "venue", "race"])


# 1号艇の負け方 × 攻める艇の勝ち方 の4分類(全国の決まり手から。そのコースの全体平均で20走分平滑化)。高/低の境は、全国のレースでの中央値
# 実績は全国133,711R(2021年以降)。cols: マスに出す数字の名前、groups: (1号艇が高か, 攻め側が高か) → (数字..., ひとこと)
PAIRS = [
    {"kim": "差し", "b": 2, "cut": (0.1141, 0.0806), "mx": (0.25, 0.20),
     "cols": ["差し決着", "2号艇1着", "2-1", "1-2"], "combos": ["2-1", "1-2"],
     "groups": {(True, True): (18.5, 21.6, 10.0, 18.2, "2号艇の差しが最も決まりやすい"),
                (True, False): (13.4, 12.9, 5.4, 14.3, "1号艇は弱めだが、2号艇は差せない。3号艇より外が勝ちやすい"),
                (False, False): (7.4, 7.4, 3.4, 19.2, "1号艇が最も堅い"),
                (False, True): (10.4, 11.7, 6.1, 25.6, "1号艇が逃げても、2号艇が2着に残りやすい(1-2が最多)")}},
    {"kim": "まくり", "b": 3, "cut": (0.1420, 0.0447), "mx": (0.35, 0.12),
     "cols": ["捲り決着", "3号艇1着", "3-1", "3-4", "1-3"], "combos": ["3-1", "3-4", "1-3"],
     "groups": {(True, True): (20.0, 18.3, 6.6, 3.8, 15.2, "3号艇の捲りが最も決まりやすい"),
                (True, False): (18.1, 12.0, 4.4, 2.3, 13.0, "1号艇は捲られやすいが、3号艇は捲れない。2号艇や4号艇の捲りに注意"),
                (False, False): (9.6, 7.7, 3.9, 1.3, 17.5, "1号艇が最も堅い"),
                (False, True): (10.9, 11.7, 5.6, 2.1, 20.4, "1号艇が逃げても、3号艇が2着に来やすい(1-3が最多)")}},
    {"kim": "まくり差し", "b": 4, "cut": (0.1132, 0.0232), "mx": (0.25, 0.08),
     "cols": ["捲り差し決着", "4号艇1着", "4-1", "4-5", "1-4"], "combos": ["4-1", "4-5", "1-4"],
     "groups": {(True, True): (13.4, 13.3, 4.2, 2.9, 11.2, "4号艇の捲り差しが最も決まりやすい(4-1が多い)"),
                (True, False): (12.9, 9.0, 2.7, 2.2, 8.4, "1号艇は弱めだが、4号艇は捲り差せない"),
                (False, False): (10.0, 7.7, 2.6, 1.8, 10.4, "1号艇が堅い"),
                (False, True): (10.2, 10.6, 3.5, 2.5, 13.4, "1号艇が逃げても、4号艇が2着に来やすい(1-4が最多)")}},
]


KIM3 = ("差し", "まくり", "まくり差し")


@st.cache_data(max_entries=1, show_spinner=False)
def kim_course_rates(stamp):
    """選手×コースごとの決まり手の率(全国)。1コースは負け方(差され・捲られ・捲り差され)、2〜6コースは勝ち方(差し・捲り・捲り差し)。
    そのコースの全体平均で20走分平滑化。戻り値: (選手×コースの表, コースごとの全体平均)"""
    K = kim_table(stamp)
    h = H[["date", "venue", "race", "regno", "course", "finish"]].copy()
    h["race"] = pd.to_numeric(h.race, errors="coerce")
    h = h.merge(K, on=["date", "venue", "race"], how="inner")
    h = h[h.kimarite.isin(["逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ"])]
    h["c"] = pd.to_numeric(h.course, errors="coerce")
    h = h[h.c.between(1, 6)]
    win = h.finish == "01"
    hit = {k: ((h.c == 1) & ~win & (h.kimarite == k)) | ((h.c >= 2) & win & (h.kimarite == k)) for k in KIM3}
    d = pd.DataFrame({"regno": h.regno, "c": h.c.astype(int), **{k: v.astype(int) for k, v in hit.items()}})
    avg = d.groupby("c")[list(KIM3)].mean()
    g = d.groupby(["regno", "c"]).agg(n=("c", "size"), **{k: (k, "sum") for k in KIM3})
    cc = g.index.get_level_values("c")
    for k in KIM3:
        g[k] = (g[k] + 20 * avg[k].reindex(cc).to_numpy()) / (g.n + 20)
    return g, avg


def kim_rates_card(regs, names):
    """各艇の、その枠のコースでの決まり手の率。全国平均より高いほど濃い色"""
    g, avg = kim_course_rates(data_stamp())
    heads = [("艇", True), ("選手", True), ("そのコースの走数", False), ("差し率 / 差され率(%)", False), ("捲り率 / 捲られ率(%)", False), ("捲り差し率 / 捲り差され率(%)", False)]
    rows = []
    for b in range(1, 7):
        reg = regs.get(b, "")
        row = [(chip(b), "l", ""), (names.get(b, ""), "l", "")]
        if (reg, b) in g.index:
            x = g.loc[(reg, b)]
            row.append((str(int(x.n)), "", ""))
            for k in KIM3:
                v, a = float(x[k]) * 100, float(avg.at[b, k]) * 100
                lift = v / a if a > 0 else 1
                sty = ("background:rgba(240,180,41,.35);font-weight:700" if lift >= 1.3 else ("background:rgba(240,180,41,.15)" if lift >= 1.1 else
                       ("color:#8b97a8" if lift <= 0.8 else "")))
                row.append((f"{v:.1f}<span style='font-size:.7rem;color:#8b97a8'> (平均{a:.1f})</span>", "", sty))
        else:
            row += [("—", "", "")] * 4
        rows.append(row)
    return ('<div class="card">'
            '<div style="font-size:.75rem;color:#8b97a8;margin-bottom:4px">1号艇は負け方(1コースで差された・捲られた・捲り差された率)、'
            '2〜6号艇は勝ち方(そのコースで差し・捲り・捲り差しで1着になった率)。(平均)は、そのコースの全選手の平均。'
            '平均の1.3倍以上は濃い黄色、1.1倍以上は薄い黄色、0.8倍以下は灰色。走数が少ない選手は平均に寄せています。</div>'
            + html_table(heads, rows) + '</div>')


# ---- 艇ごとの決まり手。「その艇が勝つなら、どの決まり手か」を全国24場の169,192レース(2023-11-15〜2026-12-16)で学習した係数。1着の確率はアプリの予想をそのまま使う
# KX_W[艇] = 差し/まくり/まくり差し/抜きなど の係数。材料は kim_split の X の順
KX_W = {2: [[-0.25,0.863,-0.483,0.076,-0.002,-0.205,-1.716,0.626,-0.679,0.86,-0.392,1.301,0.098,0.014,-0.004,-0.021,-0.048,-0.038,0.129,-0.161,-0.065,0.27,-0.209,0.061,0.016,-0.003],[1.373,-2.116,0.288,0.069,0.299,0.088,4.712,-1.926,-1.715,-0.992,-1.103,1.024,-0.11,0.063,0.035,0.013,-0.007,0.007,-0.274,0.202,-0.059,-0.139,0.483,-0.079,0.019,-0.139],[-1.188,-0.023,-0.076,0.716,-0.305,0.877,-2.23,-0.269,1.955,1.675,1.095,-2.226,-0.037,-0.105,-0.033,0.013,0.088,0.074,0.187,0.084,0.18,-0.241,-0.277,0.003,-0.096,0.041],[0.065,1.277,0.271,-0.861,0.008,-0.76,-0.766,1.57,0.438,-1.542,0.4,-0.1,0.05,0.029,0.002,-0.005,-0.034,-0.043,-0.042,-0.125,-0.056,0.11,0.003,0.015,0.062,0.1]],
        3: [[1.557,-3.448,1.742,0.313,0.223,-0.387,2.944,-3.858,0.132,-0.602,0.944,0.441,-0.082,-0.004,0.088,-0.03,0.022,0.006,0.013,-0.182,-0.03,0.049,0.055,0.084,0.237,0.041,-0.046,0.035],[-0.173,1.959,-1.658,-0.014,-0.057,-0.057,-0.493,3.219,-1.117,-1.147,-0.893,0.431,0.011,0.083,-0.106,-0.005,0.011,0.007,-0.034,0.359,-0.17,-0.078,0.241,-0.187,-0.135,-0.003,-0.042,-0.052],[-1.038,1.025,-0.133,-0.053,-0.321,0.52,-0.681,1.292,-1.313,0.993,0.05,-0.342,0.086,-0.079,-0.034,0.02,0.005,0.003,0.014,-0.153,0.269,-0.005,-0.234,0.159,-0.095,-0.046,0.099,0.026],[-0.345,0.464,0.049,-0.246,0.155,-0.076,-1.77,-0.653,2.298,0.757,-0.101,-0.531,-0.015,0.001,0.052,0.015,-0.038,-0.015,0.007,-0.024,-0.069,0.035,-0.061,-0.056,-0.007,0.009,-0.011,-0.008]],
        4: [[1.166,-1.073,-1.781,1.553,-0.356,0.491,2.277,-1.193,-4.098,1.306,0.643,1.065,-0.094,-0.003,0.067,0.047,-0.008,-0.009,0.099,-0.216,-0.028,0.202,-0.051,0.123,0.029,0.137,-0.02,-0.025,0.114,0.097],[-0.074,0.11,2.774,-2.803,0.053,-0.06,0.07,0.625,5.051,-4.149,-0.654,-0.944,0.075,0.049,-0.029,-0.112,0.016,0.002,-0.049,0.388,-0.064,-0.126,0.198,-0.056,-0.032,-0.133,-0.005,0.01,-0.015,-0.122],[-1.124,1.298,-1.02,0.774,-0.129,0.2,-0.159,1.537,-0.097,-0.983,-0.085,-0.212,0.044,-0.064,-0.033,0.02,0.011,0.023,-0.033,-0.088,0.049,-0.072,-0.134,0.058,-0.011,0.022,-0.037,0.014,-0.03,-0.067],[0.033,-0.335,0.027,0.475,0.432,-0.632,-2.188,-0.97,-0.856,3.827,0.096,0.091,-0.024,0.019,-0.006,0.045,-0.019,-0.015,-0.016,-0.084,0.044,-0.004,-0.014,-0.124,0.013,-0.025,0.062,0.001,-0.068,0.092]],
        5: [[1.042,-0.696,-0.344,-3.228,3.46,-0.235,2.159,-2.28,-1.272,-1.797,2.496,0.693,-0.049,-0.016,0.019,-0.063,0.093,0.017,0.072,-0.082,-0.065,0.185,0.002,0.046,0.111,0.042,0.144,-0.023,0.038,0.105,-0.01,0.085],[0.123,0.117,0.767,3.652,-5.395,0.737,-0.279,1.182,1.595,4.357,-5.843,-1.012,0.095,0.048,-0.002,-0.07,-0.082,0.011,-0.022,0.214,-0.096,0.006,0.155,-0.08,-0.056,-0.092,-0.132,0.031,0.007,-0.054,-0.105,-0.06],[-0.56,0.068,0.33,-0.808,1.178,-0.208,-0.609,0.413,1.677,-2.345,0.692,0.172,0.071,-0.049,-0.015,0.081,-0.08,-0.009,-0.001,-0.058,0.116,-0.034,-0.021,0.08,0.034,0.038,-0.009,-0.074,-0.017,-0.036,0.079,0.031],[-0.605,0.511,-0.753,0.384,0.757,-0.294,-1.272,0.685,-2.0,-0.216,2.655,0.148,-0.117,0.016,-0.002,0.052,0.069,-0.018,-0.05,-0.074,0.044,-0.156,-0.137,-0.046,-0.089,0.013,-0.003,0.065,-0.027,-0.015,0.036,-0.056]],
        6: [[0.39,-0.002,-1.911,-1.257,-1.348,4.128,0.98,-0.146,-0.116,-3.11,-1.485,3.876,-0.127,-0.04,0.014,0.012,0.049,0.091,0.05,-0.036,-0.041,0.111,0.023,-0.07,0.006,0.05,-0.035,-0.011,0.11,0.014,0.023,0.048,0.055,0.126],[-0.029,-0.291,0.911,1.748,2.571,-4.909,-0.354,-0.041,1.169,1.783,2.023,-4.58,0.037,0.077,-0.001,-0.017,-0.001,-0.096,0.008,0.216,-0.011,-0.195,0.132,-0.091,-0.059,-0.049,-0.134,-0.066,-0.019,-0.033,0.036,-0.064,-0.093,-0.08],[-1.49,0.633,0.655,0.523,-0.615,0.294,-0.677,1.527,1.018,0.785,0.048,-2.702,0.103,0.028,-0.018,-0.018,-0.04,-0.056,-0.051,-0.058,0.04,0.021,-0.085,0.087,0.041,0.091,0.074,0.07,-0.071,0.009,-0.032,-0.036,0.015,-0.118],[1.129,-0.34,0.345,-1.014,-0.608,0.488,0.05,-1.339,-2.072,0.542,-0.587,3.406,-0.013,-0.066,0.004,0.022,-0.008,0.061,-0.006,-0.123,0.012,0.063,-0.07,0.075,0.012,-0.092,0.095,0.008,-0.02,0.009,-0.028,0.052,0.022,0.071]]}
KX_I = {"04": {2: [1.658,0.634,-1.907,-0.386], 3: [-0.492,0.781,0.228,-0.518], 4: [-0.002,0.589,0.148,-0.735], 5: [-0.536,-0.02,0.957,-0.4], 6: [0.069,-0.0,0.537,-0.606]}, "05": {2: [1.491,0.726,-1.792,-0.425], 3: [-0.402,0.707,0.387,-0.692], 4: [-0.298,0.826,0.241,-0.769], 5: [-0.796,0.048,1.047,-0.298], 6: [-0.205,-0.063,0.653,-0.385]}}   # 場ごとの切片
KX_EXM = {"04":[-0.0207,-0.0009,0.0069,0.0008,0.0061,0.0078],"05":[-0.0157,-0.0019,0.0032,0.0038,0.0063,0.0043]}   # 展示タイム(6艇平均との差)の、枠のいつもの差
KX_P = {"差し":[0.1293,0.08866,0.01585,0.02031,0.00385,0.00271],"まくり":[0.15084,0.0359,0.04963,0.05006,0.01298,0.00501],"まくり差し":[0.11557,0.001,0.04647,0.02812,0.03461,0.00783]}   # 選手の率の、コースごとの全国平均(1コースは負け方)
KX_NIGE = {"04":0.935,"05":0.962}   # 1号艇の1着のうち、逃げの割合
KX_USUAL = {"04": {2: [10.78,4.09,0.11], 3: [1.98,7.18,4.3], 4: [2.93,4.97,3.01], 5: [0.82,1.84,3.92], 6: [0.91,1.12,1.41]}, "05": {2: [8.41,4.55,0.17], 3: [1.74,5.42,4.29], 4: [1.69,5.25,2.66], 5: [0.39,1.43,3.27], 6: [0.4,0.79,1.24]}}   # ふだんの率%(場ごとの過去3年、差し/まくり/まくり差し)
KX_SEC = {"04": {2: [54,10,None], 3: [21,17,54], 4: [37,22,40], 5: [30,27,31], 6: [24,33,40]}, "05": {2: [59,15,None], 3: [25,19,58], 4: [33,18,36], 5: [41,22,36], 6: [21,32,45]}}   # その形で勝ったときの、1号艇の2着%


def kim_split(v, d, ex, st20, win, g, avg):
    """艇×決まり手の確率。v: 場、d: 番組表の6艇、ex: 展示タイム(6艇。そろっていなければ None)、st20: 平均ST、win: 1着の確率(%)。6×5(逃げ・差し・まくり・まくり差し・抜きなど)の % を返す"""
    def rt(b, k):   # 選手の率が、コースの平均の何倍か(対数)。15走分、平均に寄せる
        p, key = KX_P[k][b - 1], (str(d[b - 1].get("regno")), b)
        if key not in g.index:
            return 0.0
        n = float(g.at[key, "n"])
        hit = max(float(g.at[key, k]) * (n + 20) - 20 * float(avg.at[b, k]), 0.0)
        return float(np.log((hit + 15 * p) / (n + 15) / p))

    def cen(x):   # 6艇の平均との差。欠けている艇は平均とみなす
        x = np.array([pd.to_numeric(y, errors="coerce") for y in x], dtype=float)
        return np.nan_to_num(x - np.nanmean(x)) if np.isfinite(x).any() else np.zeros(6)

    e = np.zeros(6) if ex is None else cen(ex) - np.array(KX_EXM[v])
    s, nat, a1 = cen(st20), cen([x.get("nat_win") for x in d]), [float(str(x.get("class")) == "A1") for x in d]
    R3 = {k: [rt(b, k) for b in range(1, 7)] for k in KIM3}
    M = np.zeros((6, 5))
    M[0, 0], M[0, 4] = win[0] * KX_NIGE[v], win[0] * (1 - KX_NIGE[v])
    for b in range(2, 7):
        X = np.array([*e, *s, *nat, *(R3[k][b - 1] for k in KIM3), *(R3[k][0] for k in KIM3)]
                     + ([*R3["まくり"][1:b - 1], *R3["まくり差し"][1:b - 1]] if b > 2 else []) + [a1[0], a1[b - 1]])
        z = np.array(KX_W[b]) @ X + np.array(KX_I[v][b])
        q = np.exp(z - z.max())
        M[b - 1, 1:] = win[b - 1] * q / q.sum()
    return M


def kim_split_all(v, B, bent):
    """その日の全レース分。{レース: (6×5の確率, 展示タイムが6艇そろっているか)}"""
    g, avg = kim_course_rates(data_stamp())
    out = {}
    for rc, x in B.groupby("race"):
        x = x.sort_values("boat")
        d = [bent.get((v, int(rc), b)) or {} for b in range(1, 7)]
        if x.boat.astype(int).tolist() != [1, 2, 3, 4, 5, 6] or not all(d):
            continue
        ok = bool(pd.to_numeric(x.exhibit, errors="coerce").notna().all())
        out[int(rc)] = kim_split(v, d, x.exhibit.tolist() if ok else None, x.f20_st.tolist() if "f20_st" in x.columns else [None] * 6, x.win.astype(float).to_numpy(), g, avg), ok
    return out


# ------------------------------------------------------------------ 前付け注意
# 全国24場の過去3年。外枠(4〜6号艇)で2コース以上内へ入ることを「前付け」とする。次の条件の選手がいた4,231レース(平和島・多摩川は307レース)の、展示前の評価 → 実際(%)
MZ_TH = {4: .8, 5: .5, 6: .5}   # 出す条件: 過去1年の前付け率。4号艇は80%未満だと、あまり前付けしない
MZ_PR = {4: [[0.8,80,72,306],[0.9,92,85,593]], 5: [[0.5,74,50,379],[0.65,81,54,381],[0.8,90,71,286],[0.9,98,84,598]], 6: [[0.5,94,50,386],[0.65,93,49,377],[0.8,92,66,288],[0.9,99,84,637]]}   # 艇番ごと: [率がこれ以上, 次も前付けした%, 予想したコースに入った%, レース数]
# 立場: 評価の高さごとに [評価がこれ未満, [1着の評価, 実際], [3連対の評価, 実際], 艇数]。立場 1=1号艇, p=外へ押される艇, s=コースが変わらない艇, m=前付けする艇
# 前付けと展示は別々に効く: 前付けの倍率×展示の判定の倍率 は、1着・3連対とも実際とほぼ同じ(5段階のどれでも、ずれは1着3%・3連対6%まで)。前付けする本人だけは、展示の効き方が弱い(1着で0.61±0.36乗)
MZ_SELF = .6
MZ_TAB = {"1":[[0.55,[39.1,28.5],[71.1,58.3],2572],[9,[67.4,53.2],[89.5,81.0],1659]],"2p":[[0.1,[6.4,10.3],[45.1,43.1],1736],[0.25,[15.9,20.2],[63.3,61.3],1922],[9,[32.6,38.0],[78.9,80.6],573]],"3p":[[0.1,[6.2,9.2],[43.7,41.8],2079],[0.25,[15.7,17.9],[61.2,58.4],1689],[9,[32.3,33.7],[77.3,76.0],463]],"4p":[[0.1,[5.5,4.8],[36.5,32.4],2186],[9,[17.2,13.8],[61.2,56.6],1146]],"5p":[[0.1,[3.9,3.4],[29.5,26.5],1455],[9,[14.9,11.2],[61.1,53.6],233]],"5s":[[0.1,[4.1,5.7],[30.8,35.6],748],[9,[15.0,23.2],[60.9,67.5],151]],"6s":[[0.1,[2.8,3.0],[25.9,28.9],2426],[9,[13.3,14.5],[64.5,63.2],117]],"4m":[[9,[16.7,16.9],[57.1,54.7],899]],"5m":[[0.1,[5.2,8.2],[35.9,40.1],987],[9,[17.7,25.9],[64.0,69.4],657]],"6m":[[0.1,[4.3,12.3],[35.1,49.1],1404],[9,[13.7,35.2],[64.5,72.9],284]]}


def mz_badge(tx):
    return f'<span style="display:inline-block;padding:0 7px;line-height:20px;vertical-align:middle;border-radius:6px;box-shadow:0 0 0 1px rgba(255,255,255,.45);font-weight:700;font-size:.76rem;background:#5b2f91;color:#f4ebff">{tx}</span>'


def mz_moved(p):
    """p: コース順の艇番。順番が崩れていない艇を一番長く残し、それ以外で2コース以上内へ入った艇"""
    keep = max((q for k in range(1, 7) for q in itertools.combinations(p, k) if list(q) == sorted(q)), key=lambda q: (len(q), [-x for x in q]))
    return [b for b in p if b not in keep and b - (p.index(b) + 1) >= 2]


@st.cache_data(max_entries=3, show_spinner=False)
def mz_rates(date_iso, stamp):
    """その日より前の1年に、外枠(4〜6号艇)で前付けした回数。{登番: (走数, [(艇番, 入ったコース), …])}"""
    X = H[(H.date >= (dt.date.fromisoformat(date_iso) - dt.timedelta(days=365)).isoformat()) & (H.date < date_iso)].sort_values(["date", "venue", "race", "boat"])
    X = X[X.groupby(["date", "venue", "race"]).boat.transform("size") == 6]
    c = pd.to_numeric(X.course, errors="coerce").fillna(0).to_numpy(int).reshape(-1, 6)
    b, rg = X.boat.to_numpy(int).reshape(-1, 6), X.regno.to_numpy().reshape(-1, 6)
    ok = (np.sort(c, 1) == np.arange(1, 7)).all(1) & (b == np.arange(1, 7)).all(1)
    c, rg, memo = c[ok], rg[ok], {}
    n = pd.Series(rg[:, 3:].ravel()).value_counts().to_dict()
    hit = {}
    for i in np.where((np.arange(1, 7) - c >= 2).any(1))[0]:
        k = tuple((np.argsort(c[i]) + 1).tolist())
        if k not in memo:
            memo[k] = [x for x in mz_moved(k) if x >= 4]
        for x in memo[k]:
            hit.setdefault(rg[i, x - 1], []).append((x, int(c[i, x - 1])))
    return {r: (n[r], h) for r, h in hit.items()}


def mz_find(bent, v, rc, rates):
    """このレースの、前付けしそうな選手。[dict(b 艇, name, n 走数, h 回数, c 予想コース, pr 次も前付けした%, pc そのコースに入った%)]"""
    out = []
    for b in (4, 5, 6):
        d = bent.get((v, int(rc), b)) or {}
        n, h = rates.get(str(d.get("regno")), (0, []))
        if n < 10 or len(h) / n < MZ_TH[b]:
            continue
        same = [c for x, c in h if x == b]
        cs = same if len(same) >= 5 else [c for _, c in h if c < b]
        c = int(np.bincount(cs).argmax())
        pr = [x for x in MZ_PR[b] if len(h) / n >= x[0]][-1]
        out.append(dict(b=b, name=d.get("name", ""), n=n, h=len(h), c=c, pr=pr[1], pc=pr[2]))
    return out


def mz_order(mz):
    """予想進入(コース順の艇番)"""
    o = [b for b in range(1, 7) if b not in [m["b"] for m in mz]]
    for m in mz:
        o.insert(m["c"] - 1, m["b"])
    return o


def kim_split_card(v, M, ok):
    """2〜6号艇の 差し・まくり・まくり差し の確率と、ふだんの何倍か。上に、確率の高い3つと、そのときの1号艇の2着"""
    sm = '<span style="font-size:.7rem;font-weight:400;color:#8b97a8">'
    U, S = KX_USUAL[v], KX_SEC[v]
    top = sorted(((float(M[b - 1, k + 1]), b, k) for b in range(2, 7) for k in range(3)), reverse=True)[:3]
    top = [x for x in top if x[0] >= 5] or top[:1]   # 5%未満は出さない
    lead = "".join(f'<div>{chip(b)} <b>{KIM3[k]} {p:.1f}%</b>' + (f' → 1号艇の2着 <b>{S[b][k]}%</b>' if S[b][k] else "") + "</div>" for p, b, k in top)

    def cell(b, k):
        p, u = float(M[b - 1, k + 1]), U[b][k]
        if u < .3:   # 2号艇のまくり差しなど、ほとんど無い形
            return "—", "", "color:#5b6675"
        x = p / u
        c = "color:#7ee29a;font-weight:700" if x >= 1.5 else ("color:#8b97a8" if x <= .6 else "")
        return f'<span style="{c}">{p:.1f}%</span><br>{sm}{x:.1f}倍</span>', "", ""

    rows = [[(chip(b), "l", "")] + [cell(b, k) for k in range(3)] for b in range(2, 7)]
    sub = "" if ok else '<div style="font-size:.78rem;color:#f0b429;margin-bottom:4px">展示タイムが入る前の見込みです。6艇そろうと計算し直します。</div>'
    return ('<div class="card"><h4>艇ごとの決まり手の確率(%)</h4>' + sub
            + '<div style="font-size:.78rem;color:#8b97a8">逃げ以外で確率の高い形(5%以上、3つまで)と、そう決まったときの1号艇の2着</div><div style="font-size:.85rem;line-height:1.9;margin-bottom:6px">' + lead + "</div>"
            + html_table([("艇", True)] + [(f'{k}<br><span style="font-weight:400">ふだんの何倍</span>', False) for k in KIM3], rows).replace('class="wrap"', 'class="wrap evt"', 1) + "</div>")


KIM_TEXT = {"差し": "差し", "まくり": "捲り", "まくり差し": "捲り差し"}
LOSE_TEXT = {"差し": "差され", "まくり": "捲られ", "まくり差し": "捲り差され"}


def _cover(d, need, mx):
    """確率の高い順に、合計がneedに届くまで(最大mx艇)選ぶ"""
    out, s = [], 0.0
    for k, v in sorted(d.items(), key=lambda x: -x[1]):
        if len(out) >= mx or (s >= need and out):
            break
        out.append(k); s += v
    return out


def tenkai_card(t, regs, names):
    """展開予想と買い方。1着の確率が高い艇ごとに、決まり手(選手の率から)、利を受ける艇、フォーメーションを出す。確率はモデルの3連単"""
    P = {tuple(int(v) for v in c.split("-")): float(p) for c, p in zip(t.combo, t.prob)}
    if not P:
        return ""
    win = {b: sum(p for c, p in P.items() if c[0] == b) for b in range(1, 7)}
    g, avg = kim_course_rates(data_stamp())

    def rates(b):
        reg = regs.get(b, "")
        if (reg, b) not in g.index:
            return None
        x = g.loc[(reg, b)]
        return {k: (float(x[k]), float(avg.at[b, k])) for k in KIM3}

    r1 = rates(1)
    blocks, tot_pts, tot_hit = [], 0, 0.0
    for b in sorted(win, key=lambda k: -win[k]):
        if win[b] < 8 or len(blocks) >= 4:
            break
        w = win[b]
        c2 = {s: sum(p for c, p in P.items() if c[0] == b and c[1] == s) / w for s in range(1, 7) if s != b}
        # 展開の説明
        if b == 1:
            how = "逃げ"
            weak = []
            if r1:
                for k in KIM3:
                    v, a = r1[k]
                    if v >= a * 1.1:
                        weak.append(f"{LOSE_TEXT[k]}{v * 100:.0f}%(平均{a * 100:.0f})")
            why = ("1号艇の負け方: " + "・".join(weak) + "。逃げても2着が入れ替わりやすい" if weak else "1号艇の負け方は平均以下。素直な逃げ")
            ben = "逃げのときは、2・3号艇が2着に来やすい(全国: 2号艇34%・3号艇29%)"
        else:
            rb = rates(b)
            if rb:
                lift = {k: rb[k][0] / rb[k][1] if rb[k][1] > 0 else 0 for k in KIM3}
                main = max(KIM3, key=lambda k: rb[k][0])
                how = KIM_TEXT[main]
                why = f"{b}号艇の勝ち方({b}コース): " + " / ".join(f"{KIM_TEXT[k]} {rb[k][0] * 100:.1f}%" + ("↑" if lift[k] >= 1.1 else "") for k in KIM3)
                if r1 and main in r1 and r1[main][0] >= r1[main][1] * 1.1:
                    why += f"。1号艇も{LOSE_TEXT[main]}やすい({r1[main][0] * 100:.0f}%)"
            else:
                main, how, why = None, "—", f"{b}号艇の{b}コースのデータが少ない"
            if main in ("差し", "まくり差し"):
                ben = "差し・捲り差しのときは、1号艇が2着に残りやすい(全国: 約5割)"
            elif main == "まくり":
                ben = (f"捲りのときは、外隣の{b + 1}号艇が2着に来やすく、1号艇は3着に残りやすい" if b <= 5 else "捲りのときは、1号艇が3着に残りやすい")
            else:
                ben = ""
        # 買い目(フォーメーション)
        s2 = _cover(c2, 0.60, 3)
        c3 = {}
        for (a, s, u), p in P.items():
            if a == b and s in s2:
                c3[u] = c3.get(u, 0.0) + p
        s3 = _cover({k: v / max(sum(c3.values()), 1e-9) for k, v in c3.items()}, 0.70, 4)
        combos = [(b, s, u) for s in s2 for u in s3 if u != s and u != b]
        hit = sum(P.get(c, 0.0) for c in combos)
        tot_pts += len(combos); tot_hit += hit
        c2txt = " ".join(f"{s}({c2[s] * 100:.0f}%)" for s in sorted(c2, key=lambda k: -c2[k])[:3])
        blocks.append(
            f'<div style="border-left:3px solid #22d3ee;padding:4px 10px;margin:6px 0;font-size:.8rem;line-height:1.6">'
            f'<b>{chip(b)} {names.get(b, "")} の{how}</b>　1着 <b>{w:.0f}%</b><br>'
            f'<span style="color:#8b97a8">{why}</span><br>'
            + (f'展開の利: {ben}<br>' if ben else "")
            + f'2着の候補(モデル): {c2txt}<br>'
            f'買い目: <b>{b}-{"".join(map(str, sorted(s2)))}-{"".join(map(str, sorted(s3)))}</b>　{len(combos)}点　的中 {hit:.1f}%'
            + (f'　損益分岐の平均オッズ {len(combos) / hit * 100:.1f}倍' if hit > 0 else "") + '</div>')
    foot = (f'<p style="font-size:.8rem;margin:8px 0 0">上の展開をすべて買うと: <b>{tot_pts}点</b>　的中 <b>{tot_hit:.1f}%</b>'
            + (f'　損益分岐の平均オッズ <b>{tot_pts / tot_hit * 100:.1f}倍</b>' if tot_hit > 0 else "") + '</p>'
            '<div style="font-size:.72rem;color:#8b97a8">1着の確率が8%以上の艇(最大4艇)を、確率の高い順に並べています。決まり手は、その選手がそのコースで最も多く勝っている形です(↑は平均の1.1倍以上)。'
            '買い目は、2着の候補を確率の合計60%まで、3着の候補を70%まで選んだフォーメーションです。確率はモデルの推定値で、買いの推奨ではありません。'
            '損益分岐の平均オッズより、実際のオッズが高い目が多い展開ほど、期待値が高くなります。</div>')
    return '<div class="card"><h4>展開予想と買い方</h4>' + "".join(blocks) + foot + '</div>'


def pair_card(cfg, regs, names, t, pw):
    """1号艇の負け方×攻める艇の勝ち方の4分類を、2×2のマスで表示する。今のレースのマスを強調"""
    kim, b = cfg["kim"], cfg["b"]
    lose, wint = LOSE_TEXT[kim] + "率", KIM_TEXT[kim] + "率"
    title = f"1号艇の{lose} × {b}号艇の{wint}"
    g, _ = kim_course_rates(data_stamp())
    r1, rb = regs.get(1, ""), regs.get(b, "")
    if (r1, 1) not in g.index or (rb, b) not in g.index:
        return f'<div class="card"><h4>{title}</h4><p style="font-size:.8rem">選手のデータがありません</p></div>'
    s, a = float(g.at[(r1, 1), kim]), float(g.at[(rb, b), kim])
    cut, mx = cfg["cut"], cfg["mx"]
    hs, ha = s >= cut[0], a >= cut[1]

    def cell(k):
        *vals, msg = cfg["groups"][k]
        on = k == (hs, ha)
        sty = ("border:2px solid #22d3ee;background:rgba(34,211,238,.14);" if on else "border:1px solid rgba(139,151,168,.35);opacity:.6;")
        lab = f'{lose} {"高" if k[0] else "低"} × {wint} {"高" if k[1] else "低"}'
        nums = "　".join(f"{c} <b>{v}%</b>" for c, v in zip(cfg["cols"], vals))
        return (f'<div style="{sty}border-radius:8px;padding:8px 10px;font-size:.78rem;line-height:1.5">'
                f'<b>{"▶ このレース　" if on else ""}{lab}</b><br>{msg}<br>{nums}</div>')

    bar = lambda v, c, m: (f'<span style="display:inline-block;width:90px;height:8px;background:rgba(139,151,168,.25);border-radius:4px;position:relative;vertical-align:middle">'
                           f'<span style="position:absolute;left:0;top:0;height:8px;width:{min(v / m, 1) * 100:.0f}%;background:#22d3ee;border-radius:4px"></span>'
                           f'<span style="position:absolute;left:{c / m * 100:.0f}%;top:-3px;height:14px;border-left:2px solid #f0b429"></span></span>')
    head = (f'<p style="font-size:.8rem;margin:0 0 6px">1号艇 {names.get(1, "")} の{lose} <b>{s * 100:.1f}%</b> {bar(s, cut[0], mx[0])}'
            f'　(境 {cut[0] * 100:.1f}%)<br>{b}号艇 {names.get(b, "")} の{wint} <b>{a * 100:.1f}%</b> {bar(a, cut[1], mx[1])}'
            f'　(境 {cut[1] * 100:.1f}%)</p>')
    lb = lambda x: f'<div style="font-size:.72rem;color:#8b97a8;text-align:center">{x}</div>'
    lv = lambda x: f'<div style="font-size:.72rem;color:#8b97a8;writing-mode:vertical-rl;text-align:center">{x}</div>'
    grid = ('<div style="display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;align-items:stretch">'
            f'<div></div>{lb(f"{b}号艇の{wint} 低")}{lb(f"{b}号艇の{wint} 高")}'
            f'{lv(f"{lose} 高")}{cell((True, False))}{cell((True, True))}'
            f'{lv(f"{lose} 低")}{cell((False, False))}{cell((False, True))}</div>')
    cp = {c: sum(float(p) for cb, p in zip(t.combo, t.prob) if cb.startswith(c + "-")) for c in cfg["combos"]}
    foot = (f'<p style="font-size:.78rem;margin:8px 0 0">このレースのモデルの確率: {b}号艇1着 <b>{pw.get(b, 0.0):.1f}%</b>　'
            + "　".join(f"{c} <b>{v:.1f}%</b>" for c, v in cp.items()) + '</p>')
    return f'<div class="card"><h4>{title}</h4>{head}{grid}{foot}</div>'


@st.cache_data(max_entries=1, show_spinner=False)
def motor_entries(stamp):
    """平和島・多摩川の出走ごとの、使ったモーター(1年ごとに全台入れ替わるので、期間も区別する)と着順"""
    En = _read_data("entries", dtype={"venue": str, "regno": str, "finish": str}, usecols=["date", "venue", "race", "regno", "finish", "motor_no"])
    En["motor_no"] = pd.to_numeric(En.motor_no, errors="coerce")
    En["fin"] = pd.to_numeric(En.finish, errors="coerce")
    En = En[En.motor_no.between(1, 99) & En.fin.between(1, 6)].copy()
    per = [int(np.searchsorted(ft.REPLACE.get(v, []), d, side="right")) for v, d in zip(En.venue, En.date)]
    En["mkey"] = En.venue + "_" + pd.Series(per, index=En.index).astype(str) + "_" + En.motor_no.astype(int).astype(str)
    En["t3"] = (En.fin <= 3).astype(float)
    En["w"] = (En.fin == 1).astype(float)
    return En


def motor_key(venue, date_iso, motor_no):
    per = int(np.searchsorted(ft.REPLACE.get(venue, []), date_iso, side="right"))
    return f"{venue}_{per}_{int(motor_no)}"


@st.cache_data(max_entries=8, show_spinner=False)
def motor_rank(venue, date_iso, stamp):
    """その日より前の、今期(モーターが入れ替わってから)の、モーターの順位。
    指標=直近60走の『3連対の上乗せ』(実際の3連対 − 乗った選手の実力から見た期待)の合計÷(走数+20)。予想のモデルのモーターの指標(mo60)と同じ考え方"""
    per = int(np.searchsorted(ft.REPLACE.get(venue, []), date_iso, side="right"))
    X = E[(E.venue == venue) & (E.date < date_iso) & E.mkey.notna()]
    X = X[X.mkey.str.startswith(f"{venue}_{per}_")]
    rows = []
    for _, g in X.groupby("mkey"):
        g = g.sort_values(["date", "race"]).tail(60)
        rows.append({"motor": int(g.motor_no.iloc[0]), "n": len(g), "adj": g.r_top3.sum() / (len(g) + 20) * 100,
                     "t3": g.top3.mean() * 100, "w": g.win.mean() * 100, "o2": g.motor_2r.iloc[-1], "last": g.date.iloc[-1]})
    if not rows:
        return pd.DataFrame(columns=["motor", "n", "adj", "t3", "w", "o2", "last", "rank"])
    D = pd.DataFrame(rows).sort_values("adj", ascending=False).reset_index(drop=True)
    D["rank"] = np.arange(1, len(D) + 1)
    return D


def motor_users(venue, date_iso):
    """モーター番号 → 今節に使っている選手(本日の番組表+直近1週間の出走)の文字列"""
    today_ = {}
    for (v, r, b), d in bent.items():
        if v != venue:
            continue
        mn = pd.to_numeric(d.get("motor_no"), errors="coerce")
        if pd.isna(mn):
            continue
        today_.setdefault(int(mn), {}).setdefault(str(d.get("name", "")), []).append(int(r))
    per = int(np.searchsorted(ft.REPLACE.get(venue, []), date_iso, side="right"))
    d0 = (dt.date.fromisoformat(date_iso) - dt.timedelta(days=6)).isoformat()
    X = E[(E.venue == venue) & (E.date >= d0) & (E.date < date_iso) & E.mkey.notna()]
    X = X[X.mkey.str.startswith(f"{venue}_{per}_")]
    past = {int(k): list(dict.fromkeys(g.name.astype(str))) for k, g in X.groupby("motor_no")}
    out = {}
    for mn in set(today_) | set(past):
        parts = [f"{nm}({'・'.join(f'{r}R' for r in sorted(rs))})" for nm, rs in today_.get(mn, {}).items()]
        parts += [f"{nm}(前日まで)" for nm in past.get(mn, []) if nm not in today_.get(mn, {})]
        out[mn] = "、".join(parts)
    return out


def _stat_row(label, x):
    f = x.fin.dropna()
    if len(f) == 0:
        return [(label, "l", ""), ("0", "", "")] + [("—", "", "")] * 5
    return [(label, "l", ""), (str(len(f)), "", ""), (f"{(f == 1).mean() * 100:.1f}", "", shade((f == 1).mean() * 100, 60)),
            (f"{(f <= 2).mean() * 100:.1f}", "", shade((f <= 2).mean() * 100, 80)), (f"{(f <= 3).mean() * 100:.1f}", "", shade((f <= 3).mean() * 100, 100)),
            (f"{f.mean():.2f}", "", ""), (num(x.st.mean(), "{:.3f}"), "", "")]


SHOW_PHOTO = True   # 選手ページの写真。外すときは False にする


def fold_note(*texts, where=None, label="説明"):
    """長い説明文を折りたたみで出す。where: st 以外(列など)に出すとき"""
    with (where or st).expander(f"ℹ️ {label}"):
        for t in texts:
            st.caption(t)

HEX_ITEMS = ["総合力", "スタート力", "イン力", "攻め力", "安定感", "当地適性"]


@st.cache_data(max_entries=1, show_spinner="能力チャートを計算中…")
def hex_stats(stamp):
    """6角形チャート用の素点(登番ごと)。直近365日の全国の走(当地適性は全期間)。
    コースの有利不利をならすため、攻め力・安定感・当地適性は「そのコースの全国平均との差」で数える。少ない走数は平均に寄せる。"""
    h = H[["date", "venue", "regno", "finish", "course", "start_time"]].copy()
    h["c"] = pd.to_numeric(h.course, errors="coerce")
    h["fin"] = pd.to_numeric(h.finish.where(h.finish.str.fullmatch(r"0[1-6]", na=False)), errors="coerce")
    h["F"] = (h.finish == "F").astype(float)
    h["st"] = pd.to_numeric(h.start_time, errors="coerce").where(lambda s: s.between(0, 0.4))
    h = h[h.c.between(1, 6)]
    ok = h.fin.notna()
    h["w"] = (h.fin == 1).astype(float).where(ok)
    h["t3"] = (h.fin <= 3).astype(float).where(ok)
    h["w_r"] = h.w - h.groupby("c").w.transform("mean")      # コース平均との差
    h["t3_r"] = h.t3 - h.groupby("c").t3.transform("mean")
    cut = (pd.to_datetime(h.date.max()) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    y = h[h.date >= cut]
    g = y.groupby("regno")
    shr = lambda s, n, k: s / (n + k)
    out = pd.DataFrame(index=g.size().index)
    n_st = g.st.count()
    # スタート力: 平均ST(小さいほど良い)。フライング1回ごとに、およそ0.01秒ぶん不利にする。走数が少ないと全体平均に寄せる
    st_mean = y.st.mean()
    out["スタート力"] = -((g.st.sum() + 10 * st_mean) / (n_st + 10) + 0.3 * g.F.sum() / (g.size() + 30))
    i1 = y[y.c == 1].groupby("regno")
    out["イン力"] = ((i1.w.sum() + 10 * y[y.c == 1].w.mean()) / (i1.w.count() + 10)).reindex(out.index)
    o = y[y.c >= 2].groupby("regno")
    out["攻め力"] = shr(o.w_r.sum(), o.w_r.count(), 20).reindex(out.index)
    out["安定感"] = shr(g.t3_r.sum(), g.t3_r.count(), 20)
    # 当地適性: 平和島・多摩川での3連対(コース補正)を、全選手と比べる(絶対評価)。全期間。
    # 当地の走数が少ないときは、その選手の全国での成績に寄せる(当地を走っていない強い選手が、不当に低く出ないように)
    allg = h.groupby("regno").t3_r
    nat = (allg.sum() / (allg.count() + 20)).reindex(out.index).fillna(0)
    K_LOCAL = 30
    for v, m in (("04", h.venue == "04"), ("05", h.venue == "05"), ("all", h.venue.isin(["04", "05"]))):
        lv = h[m].groupby("regno").t3_r
        s, n = lv.sum().reindex(out.index).fillna(0), lv.count().reindex(out.index).fillna(0)
        out["当地_" + v] = (s + K_LOCAL * nat) / (n + K_LOCAL)
    out["n_local04"] = h[h.venue == "04"].groupby("regno").size().reindex(out.index).fillna(0)
    out["n_local05"] = h[h.venue == "05"].groupby("regno").size().reindex(out.index).fillna(0)
    return out


def hex_scores(regno, venue=None):
    """6項目の0〜100点(全国の現役の中での位置)。venue: 当地適性をどの場で見るか(None なら平和島・多摩川の合計)"""
    d, tot = rating_rank(data_stamp())
    S = hex_stats(data_stamp()).reindex(d.index)
    if regno not in d.index:
        return None
    col = {"04": "当地_04", "05": "当地_05"}.get(venue, "当地_all")
    raw = {"総合力": d.R, "スタート力": S["スタート力"], "イン力": S["イン力"], "攻め力": S["攻め力"], "安定感": S["安定感"], "当地適性": S[col]}
    out = {}
    for k, s in raw.items():
        s = s.astype(float)
        out[k] = float(s.rank(pct=True).loc[regno] * 100) if pd.notna(s.loc[regno]) else np.nan
    return out


def radar_svg(vals, size=260):
    """6角形のレーダーチャート(SVG)。vals: {項目: 0〜100}"""
    import math
    cx = cy = size / 2
    R = size * 0.34
    n = len(HEX_ITEMS)
    ang = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
    pt = lambda r, a: (cx + r * math.cos(a), cy + r * math.sin(a))
    parts = ['<defs><linearGradient id="rainbow" x1="0" x2="1" y1="0" y2="0">'
             + "".join(f'<stop offset="{i / 6:.3f}" stop-color="{c}"/>' for i, c in enumerate(
                 ["#ff4b4b", "#ffa53b", "#ffe53b", "#4cd964", "#3bc9ff", "#5b6cff", "#c55bff"])) + '</linearGradient></defs>']
    for f in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(R * f, a) for a in ang))
        parts.append(f'<polygon points="{pts}" fill="none" stroke="#3a4658" stroke-width="{1.2 if f == 1 else .7}"/>')
    for a in ang:
        x, y = pt(R, a)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#3a4658" stroke-width=".7"/>')
    v = [0 if pd.isna(vals.get(k)) else vals[k] for k in HEX_ITEMS]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(R * max(x_, 2) / 100, a) for x_, a in zip(v, ang)))
    parts.append(f'<polygon points="{pts}" fill="rgba(34,211,238,.28)" stroke="#22d3ee" stroke-width="2"/>')
    for k, x_, a in zip(HEX_ITEMS, v, ang):
        lx, ly = pt(R + 30, a)
        lab, colr = tier(x_)
        txt = "—" if pd.isna(vals.get(k)) else f"{x_:.1f}"
        parts.append(f'<text x="{lx:.1f}" y="{ly - 4:.1f}" text-anchor="middle" font-size="11" fill="#c9d4e5">{k}</text>'
                     f'<text x="{lx:.1f}" y="{ly + 11:.1f}" text-anchor="middle" font-size="12" font-weight="900" font-style="italic" '
                     f'fill="{"url(#rainbow)" if lab == "S+" else colr}" stroke="#111" stroke-width="2.4" paint-order="stroke">{lab} {txt}</text>')
    return (f'<svg viewBox="-40 -6 {size + 80} {size + 12}" style="width:100%;max-width:{size + 80}px;display:block;margin:auto">'
            f'{"".join(parts)}</svg>')


def hex_card(regno, venue=None):
    try:
        sc = hex_scores(regno, venue)
    except Exception:  # noqa: BLE001
        return
    if sc is None:
        return
    where = {"04": "平和島", "05": "多摩川"}.get(venue, "平和島・多摩川")
    try:
        S = hex_stats(data_stamp())
        n_local = int(sum(S.loc[regno, f"n_local{v}"] for v in ({"04": ["04"], "05": ["05"]}.get(venue, ["04", "05"]))))
    except (KeyError, Exception):  # noqa: BLE001
        n_local = 0
    st.markdown(f'<div class="card"><h4>能力チャート</h4>{radar_svg(sc)}</div>', unsafe_allow_html=True)
    fold_note("どれも、全国の現役選手の中での位置(0〜100点。50点が真ん中)。直近1年の全国の走から計算。",
         "総合力: レーティング。スタート力: 平均STの速さ(フライングは減点)。イン力: 1コースの1着率。"
         "攻め力: 2〜6コースでの1着率(コースごとの平均との差)。安定感: 3連対率(コースごとの平均との差)。",
         f"当地適性: {where}での3連対率(コースごとの平均との差。過去3年)を、全選手と比べたもの。"
         f"{where}での走数が少ない選手は、全国での成績に寄せて計算({where} {n_local}走)。", label="能力チャートの説明")


@st.cache_data
def racer_kana():
    """登番 → フリガナ(公式の選手期別成績データから作った data/racer_kana.csv)"""
    try:
        k = pd.read_csv("data/racer_kana.csv", dtype=str, encoding="utf-8-sig")
        return dict(zip(k.regno, k.kana))
    except FileNotFoundError:
        return {}


def racer_panel(regno, key, motor=None):
    """motor: (場コード, モーター番号, 日付) 。このレースで乗るモーターとの相性を出すとき"""
    h = racer_rows(regno, data_stamp())
    idx = racer_index(data_stamp())
    info = idx[idx.regno == regno]
    nm = info.name.iloc[0] if len(info) else ""
    cl = info["class"].iloc[0] if len(info) else ""
    if h.empty:
        st.info(f"{nm or regno} の出走データがありません。")
        return
    # 選手の写真(公式サイトの画像を直接読み込む。保存はしない。読み込めないときは非表示)
    photo = (f'<img src="https://www.boatrace.jp/racerphoto/{regno}.jpg" alt="" onerror="this.style.display=\'none\'" '
             f'style="width:80px;height:auto;border-radius:6px;flex:0 0 auto">') if SHOW_PHOTO and str(regno).isdigit() else ""
    kana = racer_kana().get(str(regno), "")
    kana_html = f'<div style="font-size:.72rem;color:#8b97a8;font-weight:400;margin-bottom:1px">{kana}</div>' if kana else ""
    st.markdown(f'<div class="card" style="display:flex;gap:12px;align-items:center">{photo}<h4 style="margin:0">{kana_html}{nm}　<span style="font-weight:400;font-size:.85rem">登番 {regno}　級 {cl}　'
                f'データ: {h.date.min()} 〜 {h.date.max()}(全国 {int(h.fin.notna().sum())}走)</span></h4></div>', unsafe_allow_html=True)
    rating_card(regno)
    hex_card(regno, motor[0] if motor else None)
    o1, o2 = st.columns(2)
    scope = o1.radio("場", ["全国", "平和島", "多摩川"], horizontal=True, key=f"rp_s_{key}")
    nlast = o2.radio("範囲", ["直近30走", "直近60走", "直近100走", "すべて"], horizontal=True, index=1, key=f"rp_n_{key}")
    x = h if scope == "全国" else h[h.venue == {"平和島": "04", "多摩川": "05"}[scope]]
    if nlast != "すべて":
        x = x.tail(int(re.sub(r"\D", "", nlast)))
    st.caption(f"{scope}・{nlast}: {int(x.fin.notna().sum())}走" + (f"({x.date.min()} 〜 {x.date.max()})" if len(x) else ""))
    heads = [("", True), ("出走", False), ("1着率(%)", False), ("2連対率(%)", False), ("3連対率(%)", False), ("平均着順", False), ("平均ST", False)]
    st.markdown("**全体と、場別**")
    rows_v = [_stat_row("この範囲 全体", x)] + [_stat_row(VNAME.get(v, v), x[x.venue == v]) for v in ("04", "05") if (x.venue == v).any()]
    others = x[~x.venue.isin(["04", "05"])]
    if len(others):
        rows_v.append(_stat_row("その他の場", others))
    st.markdown(html_table(heads, rows_v), unsafe_allow_html=True)
    st.markdown("**進入コース別**(実際に走ったコース)")
    rows_c = [_stat_row(f"{int(c)}コース", x[x.c == c]) for c in range(1, 7)]
    st.markdown(html_table([("コース", True)] + heads[1:], rows_c), unsafe_allow_html=True)
    # 決まり手(勝ち方・負け方)。決まり手は、全国のレースで記録されている
    K = kim_table(data_stamp())
    xk = x.assign(race=pd.to_numeric(x.race, errors="coerce")).merge(K, on=["date", "venue", "race"], how="left")
    xk["kimarite"] = xk.kimarite.fillna("")
    xk = xk[xk.fin.notna() & (xk.kimarite != "")]
    st.markdown("**決まり手の得意・不得意**(この範囲の、1コースの時と、2〜6コースの時)")
    in1, out = xk[xk.c == 1], xk[xk.c >= 2]
    p = lambda m, n: f"{m.sum() / n * 100:.1f}" if n else "—"
    if len(in1):
        n1 = len(in1); w1 = in1.fin == 1; lose = in1.fin != 1
        st.markdown(html_table([("1コースの時", True), ("走数", False), ("逃げ(%)", False), ("差された(%)", False), ("まくられた(%)", False), ("まくり差された(%)", False), ("抜かれた他(%)", False)],
                                [[("1コース", "l", ""), (str(n1), "", ""), (p(w1, n1), "", shade(w1.mean() * 100, 80)),
                                  (p(lose & (in1.kimarite == "差し"), n1), "", ""), (p(lose & (in1.kimarite == "まくり"), n1), "", ""),
                                  (p(lose & (in1.kimarite == "まくり差し"), n1), "", ""), (p(lose & in1.kimarite.isin(["抜き", "恵まれ"]), n1), "", "")]]), unsafe_allow_html=True)
    if len(out):
        n2 = len(out); w2 = out.fin == 1
        st.markdown(html_table([("2〜6コースの時", True), ("走数", False), ("1着率(%)", False), ("差しで1着(%)", False), ("まくりで1着(%)", False), ("まくり差しで1着(%)", False), ("抜きで1着(%)", False)],
                                [[("2〜6コース", "l", ""), (str(n2), "", ""), (p(w2, n2), "", shade(w2.mean() * 100, 30)),
                                  (p(w2 & (out.kimarite == "差し"), n2), "", ""), (p(w2 & (out.kimarite == "まくり"), n2), "", ""),
                                  (p(w2 & (out.kimarite == "まくり差し"), n2), "", ""), (p(w2 & out.kimarite.isin(["抜き", "恵まれ"]), n2), "", "")]]), unsafe_allow_html=True)
    if not len(in1) and not len(out):
        st.caption("この範囲に、決まり手のデータがありません。")
    # モーターとの相性(平和島・多摩川で使ったモーター)
    try:
        ME = motor_entries(data_stamp())
        mine = ME[ME.regno == regno]
        if len(mine):
            g = mine.groupby("mkey").agg(venue=("venue", "first"), motor=("motor_no", "first"), start=("date", "min"), n=("fin", "size"),
                                         w=("w", "mean"), t3=("t3", "mean"), avg=("fin", "mean")).reset_index()
            oth = ME[ME.mkey.isin(g.mkey) & (ME.regno != regno)].groupby("mkey").agg(on=("fin", "size"), ot3=("t3", "mean"))
            g = g.merge(oth, left_on="mkey", right_index=True, how="left")
            g["diff"] = (g.t3 - g.ot3) * 100
            if motor and motor[1] not in ("", None) and pd.notna(pd.to_numeric(motor[1], errors="coerce")):
                mk = motor_key(motor[0], motor[2], pd.to_numeric(motor[1]))
                cur = g[g.mkey == mk]
                allm = ME[ME.mkey == mk]
                a = f"{VNAME.get(motor[0], motor[0])} {int(pd.to_numeric(motor[1]))}号機: 他の選手の3連対率 {allm.t3.mean() * 100:.1f}%({len(allm)}走)" if len(allm) else "このモーターの過去の成績はありません"
                b = f"　／　この選手は、このモーターで {int(cur.n.iloc[0])}走・3連対率 {cur.t3.iloc[0] * 100:.1f}%" if len(cur) else "　／　この選手が、このモーターを使うのは、初めてです"
                st.markdown(f'<div class="card"><h4>このレースで乗るモーター</h4><p style="font-size:.85rem;margin:0">{a}{b}</p></div>', unsafe_allow_html=True)
            sel = g[g.n >= 3].sort_values("n", ascending=False).head(10)
            tot = g.dropna(subset=["diff"])
            w_ = tot.n.sum()
            avg_diff = f"他の選手との差は、平均 {(tot['diff'] * tot.n).sum() / w_:+.1f}pt" if w_ else ""
            with st.expander(f"過去に使ったモーター({len(g)}台。{avg_diff})"):
                if len(sel):
                    rows_m = [[(f"{VNAME.get(r.venue, r.venue)} {int(r.motor)}号機", "l", ""), (str(r.start)[:7], "", ""), (str(int(r.n)), "", ""),
                               (f"{r.t3 * 100:.0f}", "", shade(r.t3 * 100, 100)), (num(r.ot3 * 100, "{:.0f}"), "", ""),
                               (f"{r['diff']:+.0f}" if pd.notna(r['diff']) else "—", "good" if pd.notna(r['diff']) and r['diff'] >= 10 else "", "")] for _, r in sel.iterrows()]
                    st.markdown(html_table([("モーター", True), ("使い始め", False), ("走数", False), ("3連対率(%)", False), ("他の選手(%)", False), ("差(pt)", False)], rows_m), unsafe_allow_html=True)
                    st.caption("3走以上使ったモーターのうち、走数の多い順に、最大10台。『他の選手』は、同じモーターを、他の選手が使ったときの3連対率。"
                               "3走程度では、運のぶれが大きいので、10pt以上の差(緑)でも、参考程度に見てください。")
                else:
                    st.caption("3走以上、同じモーターを使った記録がありません。")
    except Exception:  # noqa: BLE001
        pass
    # 着順の推移(10走の移動平均。下ほど良い)
    f = x.dropna(subset=["fin"]).reset_index(drop=True)
    if len(f) >= 15:
        f["no"] = np.arange(1, len(f) + 1)
        f["ma"] = f.fin.rolling(10, min_periods=5).mean()
        ch = alt.Chart(f.dropna(subset=["ma"])).mark_line(color="#22d3ee").encode(
            x=alt.X("no:Q", title="走(古い→新しい)"), y=alt.Y("ma:Q", title="10走の平均着順", scale=alt.Scale(reverse=True, domain=[1, 6])),
            tooltip=["date", "ma"]).properties(height=170)
        st.markdown("**着順の推移**(10走の移動平均。上ほど良い)")
        st.altair_chart(ch, width="stretch")
    # 直近の出走
    st.markdown("**直近5走**")
    rc = h.tail(5).iloc[::-1]
    rows_r = [[(r.date[5:], "l", ""), (VNAME.get(r.venue, r.venue), "l", ""), (f"{int(r.race)}R", "", ""), (chip(int(r.boat)), "", ""),
               (num(r.c, "{:.0f}"), "", ""), (num(r.fin, "{:.0f}") if pd.notna(r.fin) else str(r.finish), "", shade(7 - r.fin, 6) if pd.notna(r.fin) and r.fin <= 3 else ""),
               (num(r.st, "{:.2f}"), "", "")] for r in rc.itertuples()]
    st.markdown(html_table([("日付", True), ("場", True), ("R", False), ("枠", False), ("進入", False), ("着順", False), ("ST", False)], rows_r), unsafe_allow_html=True)
    # 予選の突破(平和島・多摩川の、準優勝戦がある開催)
    try:
        S = racer_series(regno, data_stamp())
    except Exception:  # noqa: BLE001
        S = pd.DataFrame()
    S = S[S.elig & (S.n >= 3)] if len(S) else S
    if len(S):
        k = int(S.advance.sum())
        st.markdown(f"**予選の突破**(平和島・多摩川の、準優勝戦がある開催): {k} / {len(S)}開催で、準優勝戦か優勝戦に進出")
        rows_s = [[(r.start.strftime("%m/%d"), "l", ""), (VNAME.get(r.venue, r.venue), "l", ""), (str(int(r.n)), "", ""), (num(r.avg, "{:.2f}"), "", ""),
                   (num(r.rate, "{:.2f}"), "", shade(r.rate, 10)), ("進出" if r.advance else "予選敗退", "good" if r.advance else "", "")] for r in S.head(8).itertuples()]
        st.markdown(html_table([("開催(開始日)", True), ("場", True), ("予選の走数", False), ("予選の平均着順", False), ("予選の得点率", False), ("結果", False)], rows_s), unsafe_allow_html=True)
        st.caption("同じ場に、連続して(間が2日以内)出走した期間を、1開催としています。進出は、準優勝戦か優勝戦に、出走したかどうかです。")
        try:
            bt, blab = yosen_border(data_stamp())
            vcodes = [v for v in ("04", "05")]
            hdr = [("予選の得点率", True)] + [(f"{VNAME[v]}(進出率)", False) for v in vcodes]
            brow = []
            for b in blab:
                row = [(b, "l", "")]
                for v in vcodes:
                    q = bt[(bt.venue == v) & (bt.b == b)]
                    row.append((f"{q['mean'].iloc[0] * 100:.0f}%({int(q['size'].iloc[0])}人)" if len(q) and q["size"].iloc[0] >= 20 else "—", "",
                                shade(q["mean"].iloc[0] * 100, 100) if len(q) and q["size"].iloc[0] >= 20 else ""))
                brow.append(row)
            _ex = st.expander("予選を突破する条件(得点率ごとの進出率)")
            _ex.markdown("- 予選は、着順ごとに得点が付きます(1着10点、2着8点、3着6点、4着4点、5着2点、6着1点)。得点の合計を、走った回数で割った**得点率**の、高い順に、準優勝戦に進みます。\n"
                        "- 通常は、上位18名(準優勝戦3レース×6名)が、準優勝戦に進みます。開催の日程や、出場人数によって、変わる場合があります。\n"
                        "- 準優勝戦では、各組の上位2着以内が、優勝戦に進みます(優勝戦は6名)。\n"
                        "- 実際の得点率には、事故点(フライング・出遅れ・欠場など)による減点も含まれます。この画面の得点率は、着順だけから計算した目安です。")
            _ex.markdown(html_table(hdr, brow), unsafe_allow_html=True)
            _ex.caption("過去の平和島・多摩川の、準優勝戦がある開催で、予選を4走以上した選手の、得点率ごとの準優進出率(実績)。20人未満の区分は、表示しません。"
                       "目安: 得点率5.5〜6.0で、進出は約5割、6.0〜6.5で、約7〜8割、7.0以上で、ほぼ進出できます。")
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------ 本体
today = dt.datetime.now(JST).date()
st.markdown('<div class="hero"><h1>🚤 ボートレース予想</h1><p>平和島・多摩川　指数v4(決まり手 × 艇の強さ × 潮 × モーター)</p></div>', unsafe_allow_html=True)

c1, c2 = st.columns([1, 2])
qp = st.query_params
# 演出モード(熱い条件の演出)の on/off。初期値はオフ。リンクで開き直しても残るよう、on のときは URL に fx=1 を付ける
if "fx_on" not in st.session_state:
    st.session_state["fx_on"] = qp.get("fx") == "1"
FXQ = "&amp;fx=1" if st.session_state["fx_on"] else ""
try:
    q_default = dt.date.fromisoformat(qp.get("d", ""))
except ValueError:
    q_default = today
date = c1.date_input("日付", q_default)
date_iso = date.isoformat()
E, mu, sd, H = load_state()
hmax = H.date.max()
note = f"成績データ: {hmax} まで"
if dt.date.fromisoformat(hmax) < date - dt.timedelta(days=2):
    note += "(⚠ 更新が止まっています。選手の直近成績が古い可能性があります)"
c2.caption(note)

try:
    prog = get_program(date_iso)
except Exception as e:  # noqa: BLE001
    prog = None
    st.error(f"番組表を取得できませんでした: {e}")
if prog is None:
    st.info(f"{date_iso} の番組表がありません(開催なし、または未公開)。")
    st.stop()
bent, brace = prog
venues = [v for v in NAMES if any(k[0] == v for k in bent)]
if not venues:
    st.info(f"{date_iso} は、平和島・多摩川の開催がありません。")
    st.stop()

# 最初に選ばれている場。リンク(v=)で開いたときはその場、そうでなければ多摩川。開いたときに1回だけ決める(途中で変わると、選んだ場が戻ってしまう)
_v0 = st.session_state.setdefault("v0", qp.get("v") or DEFAULT_V)
venue = st.radio("場", venues, index=venues.index(_v0) if _v0 in venues else 0, format_func=lambda v: NAMES[v], horizontal=True) if len(venues) > 1 else venues[0]
if len(venues) == 1:
    st.subheader(NAMES[venue])
races = sorted({k[1] for k in bent if k[0] == venue})

# ---- 選手の個別ページ(選手名のリンクから) ----
if qp.get("p"):
    _rr, _pb = qp.get("race", ""), qp.get("b", "")
    if _rr.isdigit():
        st.markdown(f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={_rr}{FXQ}" target="_self">← {NAMES[venue]} {_rr}R に戻る</a>', unsafe_allow_html=True)
    else:
        st.markdown(f'<a class="rl" href="?d={date_iso}&amp;v={venue}{FXQ}" target="_self">← レース一覧に戻る</a>', unsafe_allow_html=True)
    _motor = None
    if _rr.isdigit() and _pb.isdigit():
        _motor = (venue, (bent.get((venue, int(_rr), int(_pb))) or {}).get("motor_no"), date_iso)
        # 同じレースの選手へ切り替え(◀ 前の艇 / 1〜6号艇 / 次の艇 ▶)
        _crew = [(b, bent[(venue, int(_rr), b)]) for b in range(1, 7) if (venue, int(_rr), b) in bent and bent[(venue, int(_rr), b)].get("regno")]
        if len(_crew) >= 2:
            _href = lambda b, d: f'?d={date_iso}&amp;v={venue}&amp;race={_rr}&amp;p={d["regno"]}&amp;b={b}{FXQ}'
            _bs = [b for b, _ in _crew]
            _cur = int(_pb) if int(_pb) in _bs else _bs[0]
            _i = _bs.index(_cur)
            _prev, _next = _crew[(_i - 1) % len(_crew)], _crew[(_i + 1) % len(_crew)]
            _items = "".join(
                f'<a href="{_href(b, d)}" target="_self" style="text-decoration:none;display:inline-flex;align-items:center;gap:3px;padding:3px 8px;border-radius:8px;'
                f'border:1px solid {"#22d3ee" if b == _cur else "#232a36"};background:{"rgba(34,211,238,.12)" if b == _cur else "#11151c"};color:#e8edf5;font-size:.8rem">'
                f'{chip(b)}{d.get("name", "")}</a>' for b, d in _crew)
            st.markdown(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:6px 0 8px">'
                        f'<a class="rl" href="{_href(*_prev)}" target="_self">◀ 前の艇</a>{_items}'
                        f'<a class="rl" href="{_href(*_next)}" target="_self">次の艇 ▶</a></div>', unsafe_allow_html=True)
    racer_panel(qp.get("p"), "page", motor=_motor)
    st.stop()

ss = st.session_state
if not ss.get("qp_done"):   # レース名のリンクから開いたとき、そのレースの詳細に飛ぶ
    ss["qp_done"] = True
    if qp.get("race", "").isdigit() and int(qp["race"]) in races and qp.get("d") == date_iso and qp.get("v") == venue:
        ss["ctx"] = (date_iso, venue)
        ss["race"] = int(qp["race"])
if ss.get("ctx") != (date_iso, venue):
    ss["ctx"] = (date_iso, venue)
    ss["race"] = None

data, trained = compute(date_iso, venue, merged_before(date_iso, venue), data_stamp())
R, B, T, S2, S3 = data["races"], data["boats"], data["tri"], data["second"], data["third"]
TA = data["tri_all"]   # 3連単120通りすべて(出目入力用)
KMX = kim_split_all(venue, B, bent)   # 艇×決まり手。一覧と詳細の決まり手の確率も、この合計にそろえる
R = R.copy()
for _i, _x in R.iterrows():
    if int(_x.race) in KMX:
        for (_, _f, _), _v in zip(KIM, KMX[int(_x.race)][0].sum(0)):
            R.at[_i, _f] = int(round(float(_v)))
# 熱い条件の判定(全レース分)
HOT = {int(rc): hot_eval(B[B.race == rc].sort_values("boat"),
                         {b: (bent.get((venue, int(rc), b)) or {}).get("nat_win") for b in range(1, 7)}) for rc in races}

_mzr = mz_rates(date_iso, data_stamp())
MZ = {int(rc): mz_find(bent, venue, rc, _mzr) for rc in races}   # 前付けしそうな選手(朝の時点で分かる)

# ---- 表紙(レース一覧) ----
if ss.get("race") is None:
    st.toggle("🎰 演出モード(熱い条件が出たレースを光らせる)", value=ss["fx_on"], key="fx_toggle",
              on_change=lambda: ss.update(fx_on=ss["fx_toggle"]))
    b1, b2 = st.columns([1, 3])
    if b1.button("🔄 全レースの展示タイムを取り込む", width="stretch"):
        with st.spinner("公式サイトから展示タイムを取得中…"):
            n, tot = fetch_exhibit(date_iso, venue, races)
        if n == 0:
            st.warning("展示タイムを取得できたレースがありません(展示前、またはサイトに接続できません)。レースを開いて、手入力もできます。")
        else:
            st.success(f"{n}/{tot} レースで展示タイムを取り込みました。")
        st.rerun() if n else None
    n_ex = int(B.groupby("race").exhibit.apply(lambda s: s.notna().all()).sum())
    n_ori = int(B.groupby("race").ori_lap.apply(lambda s: s.notna().sum() >= 5).sum()) if venue == "05" and "ori_lap" in B.columns else None
    b2.caption(f"展示タイム入りのレース: {n_ex}/{len(races)}" + ("" if n_ori is None else f"　／　オリジナル展示入り: {n_ori}/{len(races)}")
               + f"　／　モデルの学習: {trained} まで")
    MXW = B.groupby("race").win.max()
    EXOK = B.groupby("race").exhibit.apply(lambda s: len(s) == 6 and s.notna().all()).to_dict()
    if ss["fx_on"]:   # 画面下の保留表示のように、全レースの保留玉を並べる(押すとそのレースへ)
        _balls = []
        for rc in races:
            h = HOT.get(int(rc), [])
            col = "myst" if h else (None if EXOK.get(int(rc)) else "pre")   # 中身(色・艇)はレースページで PUSH するまで秘密
            tip = "演出あり" if h else ("通常" if EXOK.get(int(rc)) else "展示前")
            _balls.append(f'<a href="?d={date_iso}&amp;v={venue}&amp;race={int(rc)}{FXQ}" target="_self" title="{tip}" '
                          f'style="display:inline-flex;flex-direction:column;align-items:center;gap:2px;text-decoration:none;color:#8b97a8;font-size:.7rem">'
                          f'{fx_ball(col, tip, 26)}{int(rc)}R</a>')
        st.markdown('<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end;padding:8px 12px;margin:4px 0 8px;'
                    'background:#0b0f15;border:1px solid #232a36;border-radius:14px"><span style="color:#8b97a8;font-size:.75rem;align-self:center">保留</span>'
                    + "".join(_balls) + "</div>", unsafe_allow_html=True)
    heads = [("R", True), ("締切", False), ("型(本命の1着%)", False), ("1号艇の1着(%)", False), ("逃げ(%)", False), ("差し(%)", False), ("まくり(%)", False),
             ("まくり差し(%)", False), ("万舟(%)", False), ("逃げやすいスリット(%)", False), ("潮", True), ("潮の判定", True), ("本命の3連単", False), ("確率(%)", False)]
    if ss["fx_on"]:
        heads.insert(1, ("演出", True))
    rows = []
    for _, x in R.iterrows():
        mando_hot = pd.notna(x.mando) and x.mando >= 25
        fxc = [((f'<span class="fxb">{fx_ball("myst", "演出あり", 14)}<span class="fxw" style="color:#e8edf5">演出あり</span></span>' if HOT.get(int(x.race)) else "")
                or (fx_ball(None, "通常", 14) if EXOK.get(int(x.race)) else fx_ball("pre", "展示前", 14)), "l", "")] if ss["fx_on"] else []
        rows.append([(f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={int(x.race)}{FXQ}" target="_self">{int(x.race)}R</a>' + "".join(f'<br>{mz_badge(f"前付け{m['b']}")}' for m in MZ[int(x.race)]), "l race", ""), *fxc, (x.deadline or "—", "", ""),
                     (f"{kata(MXW[x.race])[0]} ({MXW[x.race]:.0f})", "", kata(MXW[x.race])[1]), (num(x.p1), "", shade(x.p1, 100)),
                     (num(x.p_nige), "", ""), (num(x.p_sashi), "", ""), (num(x.p_makuri), "", ""), (num(x.p_mz), "", ""),
                     (num(x.mando), "hot" if mando_hot else "", ""), (num(x.get("p_slit")), "", ""), (x.tide or "—", "l", ""), (x.tide_judge or "—", "l", ""),
                     (combo_html(x.top_combo), "", ""), (num(x.top_prob, "{:.1f}"), "", "")])
    st.markdown(html_table(heads, rows), unsafe_allow_html=True)
    st.caption("レース名(1R, 2R …)を押すと、そのレースの詳細ページに移ります。"
               + ("「前付け6」は、6号艇の選手が内のコースへ入ってきそうなレースです(過去1年、外枠の半分以上で前付けした選手)。1号艇の1着が下がりやすくなります。" if any(MZ.values()) else ""))
    if ss["fx_on"]:
        fold_note("演出: 過去の平和島・多摩川(約13,500レース)で、1着率が大きく上がった条件に当てはまった艇を光らせます。展示タイムが6艇そろったレースだけ判定します(点線の玉は展示前)。"
                  "一覧では「?」の玉だけで、どの艇・どの色かは、レースページで PUSH ボタンを押すまで分かりません。押したあとは、熱いほどブラックアウトや復活の分岐に進みます。",
                  "色はパチンコの信頼度の順で、そのときの1着率で決めています: 青 チャンス(25%未満) < 緑 好機(25〜39%) < 赤 熱(40〜69%) < 金 激アツ(70〜84%) < 虹 超激アツ(85%以上)。"
                  "虹でも確定ではなく、10回に1〜2回は負けます。詳細ページでは、STEPの数が多いほど熱いです。",
                  "1号艇 — 虹: 全国勝率1位・展示1位・平均ST1位・他にA1がいない(87%) / 金: A1級・展示1位・平均STが2〜4号艇より速い(75%) / 赤: 全国勝率1位・展示1〜2位(68%)。普段は49%。",
                  "2〜6号艇 — 全国勝率1位・1号艇より展示0.1秒以上速い(2・3号艇 赤 約46% / 4・5号艇 緑 27〜39% / 6号艇 青 16%) / "
                  "絶好調(直近10走2.5着以内)・展示1位、または2号艇の一周タイムが断トツ(2位に0.4秒以上差、多摩川)(青〜緑 12〜30%)。1着率は普段の2〜5倍です。",
                  "出る頻度(1場の1日、過去1,141日の平均): 虹 0.16回 / 金 0.31回 / 赤 1.3回 / 緑 1.2回 / 青 0.7回。", label="演出の条件")
    fold_note("型: 本命(1着確率が最も高い艇)の確率が、55%以上なら「明確」、35%未満なら「混戦」。混戦は、点数が増えて回収率も上がりにくいので、見送りも選択肢です。",
         "逃げやすいスリット(%): 各艇の平均STだけから予想した、スリットの形が「逃げやすい形」(内側から順に先行・横一線・1,2が先行・スロー勢が先行・2号艇の壁なし・中へこみ・その他)になる確率。"
               "1着率の計算には使っていない独立した参考値です(検証: 約50〜75%の範囲。高いほど、逃げ率が約43%→61%と上がる傾向。当たりはゆるやか)。", label="表の見方")
    with st.expander(f"⚙️ {NAMES[venue]}のモーター順位(今期)"):
        MR = motor_rank(venue, date_iso, data_stamp())
        if not len(MR):
            st.caption("この日より前の、今期のモーターの成績がありません。")
        else:
            st.caption("直近60走の成績から、乗った選手の実力を引いた『3連対の上乗せ』の高い順です。予想のモデルが使っているモーターの指標と、同じ考え方です。"
                       "走数が少ないモーターは、順位があてになりません。")
            users = motor_users(venue, date_iso)
            mrows = [[(str(int(r["rank"])), "l", ""), (f"{int(r.motor)}号機", "l", ""), (users.get(int(r.motor), "—"), "l", ""),
                      (f"{r.adj:+.1f}", "", shade(max(r.adj, 0), 15)), (f"{r.t3:.0f}", "", shade(r.t3, 100)),
                      (f"{r.w:.0f}", "", ""), (num(r.o2, "{:.1f}"), "", ""), (str(int(r.n)) + ("" if r.n >= 15 else "(少)"), "", "")]
                     for _, r in MR.iterrows()]
            st.markdown(html_table([("順位", True), ("モーター", True), ("今節の使用選手", True), ("上乗せ(pt)", False), ("3連対率(%)", False), ("1着率(%)", False),
                                    ("公式2連率(%)", False), ("走数", False)], mrows), unsafe_allow_html=True)
            st.caption("今節の使用選手: 本日の番組表の、選手(カッコ内は出走するレース)。本日出走しない選手は、直近1週間に、そのモーターを使った選手を、『前日まで』と表示します。")
    st.query_params.clear()
    if ss["fx_on"]:
        st.query_params["fx"] = "1"
    st.stop()

# ---- 詳細ページ ----
race = ss["race"]
r = R[R.race == race].iloc[0]
st.query_params.update({"d": date_iso, "v": venue, "race": str(race)})
idx = races.index(race)
n1, n2, n3 = st.columns(3)
if n1.button("← レース一覧", width="stretch"):
    ss["race"] = None
    st.query_params.clear()
    st.rerun()
if n2.button("‹ 前のレース", width="stretch", disabled=idx == 0):
    ss["race"] = races[idx - 1]
    st.rerun()
if n3.button("次のレース ›", width="stretch", disabled=idx == len(races) - 1):
    ss["race"] = races[idx + 1]
    st.rerun()
st.header(f"{NAMES[venue]} {race}R　締切 {r.deadline or '—'}")
_wnow = P.wind_now(venue, race, date_iso)
_cond = ([f"潮: {r.tide}　→　{r.tide_judge}"] if r.tide else []) + ([f"風(展示のころ): {_wnow[1]} {_wnow[0]:.0f}m"] if _wnow else [])
if _cond:
    st.caption("　／　".join(_cond))
_hot = HOT.get(int(race), []) if ss["fx_on"] else []
if _hot:
    _bb0 = B[B.rid == r.rid]
    _nm0 = {int(x.boat): str(x["name"]) for _, x in _bb0.iterrows()}
    _ri0 = racer_index(data_stamp()).drop_duplicates("name", keep="last").set_index("name").regno.to_dict()
    _rg0 = {int(x.boat): (str(x.regno) if "regno" in _bb0.columns and pd.notna(x.get("regno")) else str(_ri0.get(str(x["name"]), "")))
            for _, x in _bb0.iterrows()}
    # 状態: 未(開幕ステージ → PUSHボタン) → push(押した直後: 分岐 → 文字ストック → STEP → カットイン → パネル) → done(結果だけ)
    _fxk = (date_iso, venue, race)
    _fst = ss.setdefault("fx_state", {})
    _col0 = fx_color(_hot[0][1])[0]
    _plan = fx_plan(_col0, int(date_iso.replace("-", "")) * 100 + int(venue) * 13 + int(race))   # 予告・フェイク(レースごとに固定)
    if _fst.get(_fxk) is None:
        _stv = {int(x.boat): pd.to_numeric(x.get("f20_st"), errors="coerce") for _, x in _bb0.iterrows()}
        _sh, _tp = fx_stage(_hot, _stv, _nm0, _plan)
        _gold = (" .st-key-fxpush button { background:radial-gradient(circle at 35% 28%,#fffbe0 0 10%,#ffd54a 40%,#a87400 85%) !important; }"
                 " .st-key-fxpush button p { color:#3b2600; text-shadow:0 1px 0 #fff3b8; }") if _plan["button"] else ""
        st.markdown(_sh + f"<style>.st-key-fxpush {{ animation-delay:{_tp:.2f}s; }}{_gold}</style>", unsafe_allow_html=True)
        if st.button("PUSH!", key="fxpush"):
            _fst[_fxk] = "push"
            st.rerun()
    else:
        _anim = _fst[_fxk] == "push"
        _fst[_fxk] = "done"   # 演出は押した直後の1回だけ。次からは結果だけ
        _html = []
        if _anim:
            _bh, _dl, _ = fx_branch(_col0, _plan)
            _html.append(_bh)
            _sk, _ts = fx_stock(_hot[0][0], _col0, _dl, _plan["try"])
            _html.append(_sk)
            _dl += _ts
            _t0 = _dl
            for i, (b, p, why) in enumerate(_hot):   # 2艇目以降は、前の演出が終わってから出す
                cut = FX_CI_SEC if i == 0 else 0.0
                if cut:
                    _html.append(fx_cutin(b, p, _nm0.get(b, ""), _rg0.get(b, ""), _dl + fx_color(p)[2] * .35 + .3))
                _html.append(fx_banner(b, p, why, _nm0.get(b, ""), _dl, cut))
                _dl += fx_color(p)[2] * .35 + .8 + cut
            if _col0 == "rainbow":
                _html.append(fx_confetti(_t0 + fx_color(_hot[0][1])[2] * .35 + .35 + FX_CI_SEC))
        else:
            _html.append(fx_stock(_hot[0][0], _col0)[0])
            _html += [fx_banner(b, p, why, _nm0.get(b, "")) for b, p, why in _hot]
        st.markdown("".join(_html), unsafe_allow_html=True)

# 展示タイム(取り込み/手入力)
bb = B[B.rid == r.rid].sort_values("boat")
f1, f2 = st.columns([1, 3])
if f1.button("このレースの展示タイムを取り込む", width="stretch"):
    with st.spinner("取得中…"):
        n, tot = fetch_exhibit(date_iso, venue, [race])
    if n:
        st.rerun()
    st.warning("展示タイムを取得できませんでした(展示前、またはサイトに接続できません)。下で手入力できます。")
with st.expander("展示タイムを手入力して、再計算する", expanded=False):
    with st.form(f"manual_{race}"):
        cols = st.columns(6)
        vals = {}
        for i, (_, b) in enumerate(bb.iterrows()):
            vals[int(b.boat)] = cols[i].number_input(f"{EMOJI[int(b.boat) - 1]} {int(b.boat)}号艇", min_value=0.0, max_value=9.99,
                                                    value=0.0 if pd.isna(b.exhibit) else float(b.exhibit), step=0.01, format="%.2f")
        st.caption("0.00 は未入力として扱います。6艇すべて入れると、展示タイムの差を使った予想になります。")
        if st.form_submit_button("この値で再計算"):
            m = exh_store()["manual"].setdefault((date_iso, venue), {}).setdefault(race, {})
            for k, v in vals.items():
                if v > 0:
                    m[k] = round(v, 2)
                else:
                    m.pop(k, None)
            st.rerun()

# 艇の表
_ri = racer_index(data_stamp())
_by_name = _ri.drop_duplicates("name", keep="last").set_index("name").regno.to_dict()
_reg = {int(x.boat): (str(x.regno) if "regno" in bb.columns and pd.notna(x.get("regno")) else _by_name.get(str(x["name"]), ""))
        for _, x in bb.iterrows()}


def name_link(x):
    """選手名を、その選手の個別ページへのリンクにする"""
    reg = _reg.get(int(x.boat), "")
    if not reg:
        return str(x["name"])
    return f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={race}&amp;p={reg}&amp;b={int(x.boat)}{FXQ}" target="_self">{x["name"]}</a>'


_MR = motor_rank(venue, date_iso, data_stamp())
_MRI = _MR.set_index("motor") if len(_MR) else _MR


def motor_rank_cell(x):
    """この艇のモーターの順位(今期の全モーター中)。上位1/3は緑、下位1/3は黄色"""
    mn = pd.to_numeric((bent.get((venue, race, int(x.boat))) or {}).get("motor_no"), errors="coerce")
    if pd.isna(mn) or not len(_MR) or int(mn) not in _MRI.index:
        return ("—", "", "")
    r = _MRI.loc[int(mn)]
    tot = len(_MR)
    st_ = "color:#3fb950;font-weight:700" if r["rank"] <= tot / 3 else ("color:#f0b429;font-weight:700" if r["rank"] > tot * 2 / 3 else "")
    return (f"{int(mn)}号機 {int(r['rank'])}位/{tot}" + ("" if r.n >= 15 else "(少)"), "", st_)


_t = TA[TA.rid == r.rid]
_p2 = {}   # 各艇の2連対率(%): 3連単120通りのうち、その艇が1着か2着の出目の確率の合計
for _cb, _pb in zip(_t.combo, _t.prob):
    _a, _b = _cb.split("-")[:2]
    _p2[int(_a)] = _p2.get(int(_a), 0.0) + float(_pb)
    _p2[int(_b)] = _p2.get(int(_b), 0.0) + float(_pb)

def rating_cell(x):
    """全国のレーティング順位と、この枠(=コース)を走ったときの5段階。上位20%は緑、下位20%は黄色"""
    try:
        d, tot = rating_rank(data_stamp())
    except Exception:  # noqa: BLE001
        return [("—", "", "")] * 2
    reg = _reg.get(int(x.boat), "")
    if reg not in d.index:
        return [("—", "", "")] * 2
    rr, c = d.loc[reg], int(x.boat) - 1
    g = RT_GROUPS[RT_CGROUP[c]][0]
    rc = rr["rc_" + g]
    return [(f"{tier_badge(rr.R_sc)} <b>{rr.R_sc:.1f}点</b><br><span style=\"font-size:.7rem;color:#8b97a8\">{int(rr.R_rk)}位</span>", "", ""),
            (f"{tier_badge(rr[g + '_sc'])} <b>{rr[g + '_sc']:.1f}点</b><br><span style=\"font-size:.7rem;color:#8b97a8;font-weight:400\">"
             f"{g} {int(rr[g + '_rk'])}位 / <span style=\"{rc_style(rc)}\">{rc_label(rc)}</span></span>", "", "")]


_cnt = lambda c: int(bb[c].notna().sum()) if c in bb.columns else 0
_ORI_TAB = _cnt("lap") > 0 or (venue != "05" and _cnt("exhibit") == 6)   # 下の展示の表が出るか。出るときは、展示タイムはそちらだけに出す
heads = [("艇", True), ("選手", True), ("級", True), ("調子", True), ("全国順位", False), ("この枠(コース別)", False), ("1着率(%)", False), ("2連対率(%)", False), ("3連対率(%)", False), ("平均ST", False)] + ([] if _ORI_TAB else [("展示タイム", False)]) + [("モーター2連率(%)", False), ("モーター順位", False)]
_hotb = {b: fx_color(p)[0] for b, p, _ in _hot} if ss.get("fx_state", {}).get((date_iso, venue, race)) else {}   # PUSH するまでは出さない
rows = [[(chip(x.boat) + (" " + fx_ball(_hotb[int(x.boat)], size=14) if int(x.boat) in _hotb else ""), "l", ""),
         (name_link(x) + ("<br>" + mz_badge("前付け") if int(x.boat) in [m["b"] for m in MZ[int(race)]] else ""), "l", ""), (str(x["class"]), "l", ""), form_cell(x.get("f10")), *rating_cell(x), (num(x.win, "{:.1f}"), "", shade(x.win, 80)),
         (num(_p2.get(int(x.boat)), "{:.1f}"), "", shade(_p2.get(int(x.boat)), 100)),
         (num(x.top3, "{:.1f}"), "", shade(x.top3, 100)), (num(x.get("f20_st"), "{:.3f}"), "", ""), *([] if _ORI_TAB else [(num(x.exhibit, "{:.2f}"), "", "")]), (num(x.motor_2r, "{:.1f}"), "", ""), motor_rank_cell(x)]
        for _, x in bb.iterrows()]
st.markdown(html_table(heads, rows), unsafe_allow_html=True)
st.caption("選手名を押すと、その選手の個別ページ(成績・決まり手・モーター・予選突破)に移ります。")
fold_note("全国順位: レーティングの総合力を、全国の現役選手の中での位置で0〜100点にしたもの(1位=100点、真ん中=50点)と、その順位。"
     "ランク: S+ 97点以上 / S 90〜 / A 75〜 / B 55〜 / C 35〜 / D 15〜 / E 15点未満。",
     "この枠(コース別): 総合力に、この枠のコースの得手不得手を足した強さを、全国の現役選手の中での位置で0〜100点にしたもの(ランクは全国順位と同じ区切り)。"
     "下は、そのコースでの全国順位と、得手不得手(緑は得意、黄色は苦手、±0.05未満は並み)。",
     "調子: 直近10走の平均着順で5段階。絶好調(2.5着以内) / 好調(〜3.0) / 普通(〜3.7) / 不調(〜4.3) / 絶不調(4.3より悪い)。"
     "枠の差を除いた1着率は、絶好調で普段の1.5倍、絶不調で0.5倍(平和島・多摩川の過去3年)。",
     "平均ST: 直近20走のST(秒。小さいほど速い)。",
     "モーター順位: 今期の全モーターの中での順位です。直近60走の成績から、乗った選手の実力を引いた力の高い順で、緑は上位3分の1、黄色は下位3分の1です。(少)は、走数が15走未満で、あてになりません。",
     label="出走表の見方")


# オリジナル展示(展示航走の一周・まわり足・直線)の表
GOOD, BAD = "color:#3fb950;font-weight:700", "color:#f0b429;font-weight:700"
RAW = "color:#8b97a8"   # 生のタイム(一周・まわり足・直線)は、枠で速さが違う(1号艇が速く出る)ので、色分けしない


def _ori_col(col):
    """艇 -> 値。値がある艇だけ"""
    return {int(x.boat): float(x[col]) for _, x in bb.iterrows() if col in bb.columns and x.get(col) is not None and pd.notna(x.get(col))}


def _rank_style(vals, b):
    """その列で一番速い艇は緑、一番遅い艇は黄色(3艇以上そろったとき)"""
    if b not in vals or len(vals) < 3:
        return ""
    return GOOD if vals[b] == min(vals.values()) else (BAD if vals[b] == max(vals.values()) else "")


# 一周の「枠のいつもの差」(レース平均との差の平均。多摩川の過去3年)。1号艇は内側を回るので、ふだんから約0.35秒速く出る
UP_HI, UP_LO, UP_MINP = 1.2, 0.8, 2.0   # 展示↑/展示↓の目印(補正での確率の倍率、確率%の下限)


def up_cell(u, prob):
    """3連単の表の「展示」列: オリジナル展示の補正で確率が何倍になったか"""
    try:
        u = float(u)
    except (TypeError, ValueError):
        return ("", "", "")
    if u != u or prob < UP_MINP:
        return ("", "", "")
    if u >= UP_HI:
        return (f"↑×{u:.2f}", "", "background:rgba(46,160,67,.28);font-weight:700")
    if u <= UP_LO:
        return (f"↓×{u:.2f}", "", "background:rgba(220,60,60,.22)")
    return (f"×{u:.2f}", "", "color:#8b97a8")


LAP_OFF = {1: -0.35, 2: -0.07, 3: 0.06, 4: 0.10, 5: 0.13, 6: 0.13}


# 判定の5段階(言葉, セルの色)。バフ/デバフの言葉と色は「展示の判定」と「前付けの判定」だけに使う
LV = [("大バフ", "background:rgba(63,185,80,.38);color:#d7ffe0;font-weight:700"), ("バフ", "background:rgba(63,185,80,.16);color:#3fb950;font-weight:700"),
      ("普通", "color:#8b97a8"), ("デバフ", "background:rgba(240,180,41,.16);color:#f0b429;font-weight:700"),
      ("大デバフ", "background:rgba(248,81,73,.32);color:#ffd9d6;font-weight:700")]
SUB = '<br><span style="font-size:.7rem;font-weight:400;opacity:.85">'


def lap_diff_cell(raw, b):
    """一周の平均との差から、枠のいつもの差を引いた秒数。展示の判定と物差しが違うので、バフ/デバフとは書かない"""
    return (f"{raw - LAP_OFF[b]:+.2f}{SUB}平均との差 {raw:+.2f}</span>", "", "")


# 展示の判定と「過去の倍率」。予想の確率には入れず、人気薄が来る/本命が飛ぶ根拠として、独立に見せる。
# 展示前の評価(枠・級別・勝率・モーターだけ)が同じくらいで、判定も同じだった艇が、評価の何倍来たか。
# 数字は多摩川 2023-11-24〜2026-12-08 の6,893レースから。作り直しと照合は、手元の python evid/evid_all.py(平和島・検証結果の数字も)
EV_W1 = [-1.368, -1.4922, -1.6419, -2.2123, -2.9084, 0.5367, 0.0507, 0.1479, 0.2072, 0.0877, -0.0572, -0.1362, 0.2441]   # 1着の評価
EV_W3 = [-1.0577, -1.1701, -1.4255, -1.8136, -2.235, 0.5611, 0.1274, 0.1862, 0.1867, 0.0516, -0.1425, -0.0312, 0.2602, 1.2111]   # 3連対の評価(最後は切片)
EV_W4 = [0.1739, 5.529, 0.438, 1.127]   # 4つのタイムの重み(一周, 展示, まわり足, 直線。1秒あたり)
EV_CUT4 = [-0.2176, 0.003, 0.3795, 0.8102]   # 4つのタイムの判定の境
EV_CUT = (-0.4, 0.0, 0.7, 1.5)   # 一周+9×展示 の判定の境。大バフ ≤-0.4 < バフ ≤0 < 普通 < 0.7 ≤ デバフ < 1.5 ≤ 大デバフ
# 評価の高さ(a:10%未満 b:〜25% c:〜55% d:55%以上) × 判定(大バフ〜大デバフ) → [1着 [評価%, 実績%], 3連対 [評価%, 実績%], 艇数]。d は「外す率」(画面では ev_in で来る率に直す)、k は重なり
EV_TAB = {"a": [[[5.2, 10.2], [36.9, 46.3], 667], [[5.1, 8.5], [36.5, 44.2], 1301], [[4.9, 6.0], [35.0, 38.9], 5830], [[4.6, 4.2], [33.1, 32.4], 9233], [[4.1, 2.5], [30.6, 24.8], 5650]],
          "b": [[[16.2, 25.5], [63.4, 69.4], 509], [[16.0, 19.4], [62.6, 69.8], 1016], [[15.6, 16.8], [61.7, 64.2], 3305], [[15.1, 13.5], [61.0, 59.0], 3544], [[14.8, 8.4], [60.0, 51.8], 1325]],
          "c": [[[40.6, 51.1], [76.1, 82.5], 870], [[39.9, 45.1], [76.0, 80.5], 1005], [[38.5, 37.7], [75.4, 74.1], 2168], [[36.6, 30.7], [74.9, 70.6], 1417], [[35.0, 24.0], [74.7, 68.6], 334]],
          "d": [[[31.7, 26.5], [11.2, 8.2], 932], [[33.1, 29.9], [12.0, 9.9], 730], [[33.5, 34.4], [12.1, 12.8], 1049], [[34.2, 47.1], [12.6, 17.6], 414], [[33.9, 52.5], [12.6, 22.0], 59]],
          "k": [[4.9, 11.9], [38.0, 48.8], 336]}
# 多摩川の「良い材料」(EV_GOOD の5つ)の数で分けた倍率。a: 穴でバフ以上 [2つ以下, 3つ以上] / p: 穴で普通・展示0.04秒以上早い・3つ以上 / b: 評価10〜25%でバフ以上 [2つ以下, 3つ以上]
EV_GOOD = ["左隣が<br>遅い", "STが左隣<br>より早い", "モーター<br>が良い", "いつもより<br>早い", "本命の展示<br>が遅い"]
EV_MAT = {"a": [[[5.2, 8.2], [36.4, 43.9], 1328], [[5.1, 12.3], [37.5, 47.5], 505]], "p": [[4.9, 11.7], [35.2, 43.5], 308], "b": [[[16.0, 20.4], [62.5, 69.7], 1071], [[16.2, 26.7], [64.0, 74.2], 326]]}
# 平和島(2023-11-18〜2026-11-22 の6,572レース)。判定は展示タイムだけで、6艇平均との差の5段階。「外す率」のデバフ以下は艇数が少ないので1つにまとめた
EV04_CUT = (-0.08, -0.04, 0.04, 0.08)
EV04_W1 = [-0.9506, -1.0025, -1.2437, -1.6933, -2.3571, 0.5274, 0.0221, 0.1417, 0.1711, 0.1397, 0.0746, -0.1212, 0.3785]
EV04_W3 = [-0.6941, -0.8863, -1.1004, -1.5163, -1.7876, 0.5540, 0.1036, 0.1543, 0.1647, 0.1090, -0.0513, -0.0675, 0.3361, 0.9080]
EV04_TAB = {"a": [[[5.0, 9.2], [32.9, 37.5], 1161], [[5.1, 5.8], [32.4, 35.4], 2421], [[5.1, 5.0], [32.4, 33.1], 9785], [[4.9, 4.1], [31.8, 29.9], 3322], [[4.5, 3.1], [30.0, 23.5], 1939]],
            "b": [[[16.3, 22.5], [59.1, 66.0], 902], [[15.9, 19.2], [58.0, 63.1], 1876], [[15.9, 15.9], [58.0, 57.6], 6465], [[15.5, 12.1], [57.3, 52.4], 1863], [[15.4, 11.3], [56.9, 52.0], 920]],
            "c": [[[38.3, 45.3], [74.8, 77.8], 784], [[37.4, 41.2], [74.4, 77.6], 1462], [[36.4, 34.4], [74.4, 73.9], 3627], [[35.6, 32.3], [74.1, 70.4], 777], [[34.9, 31.9], [74.3, 67.5], 345]],
            "d": [[[33.6, 27.6], [11.6, 8.1], 333], [[34.7, 32.7], [11.8, 11.1], 441], [[34.4, 38.2], [11.8, 13.3], 787], [[34.7, 42.3], [11.8, 14.9], 222], [[34.7, 42.3], [11.8, 14.9], 222]]}
# 展示の検証結果(場ごと。過去3年、平和島6,572・多摩川6,893レース)。[1着 [評価%, 実績%], 3連対 [評価%, 実績%], 艇数, 4つの時期ごとの1着の倍率]
XF = {"04": {"F10_a": [[5.0, 11.2], [33.3, 40.5], 627, [1.76, 2.8, 2.74, 1.83]],
             "F8_a": [[5.0, 9.2], [32.9, 37.5], 1161, [1.65, 2.24, 2.14, 1.47]],
             "L10s_a": [[5.3, 8.0], [34.9, 38.4], 867, [1.74, 1.67, 1.56, 1.22]],
             "L10s_b": [[16.0, 24.7], [58.9, 67.8], 684, [1.67, 1.37, 1.59, 1.56]],
             "NT_f": [[8.6, 14.9], [39.5, 47.0], 281, [1.19, 1.83, 2.46, 1.79]],
             "B1_top": [[47.1, 51.9], [76.8, 78.4], 1627, [1.07, 1.1, 1.13, 1.11]],
             "B1_s4": [[42.4, 37.9], [73.4, 68.0], 907, [0.8, 1.0, 0.89, 0.89]],
             "last_a": [[4.8, 3.4], [31.0, 26.9], 4114, [0.63, 0.86, 0.61, 0.76]],
             "last_b": [[15.5, 12.5], [57.2, 53.0], 2160, [0.87, 0.79, 0.89, 0.69]],
             "F47_a": [[5.1, 5.8], [32.4, 35.4], 2421, [1.28, 1.14, 0.97, 1.17]],
             "B1_d2": [[42.0, 41.0], [73.4, 72.5], 488, [0.99, 1.0, 1.05, 0.89]]},
      "05": {"F10_a": [[4.6, 13.6], [35.2, 48.5], 295, [1.7, 2.72, 5.22, 3.3]],
             "L10s_a": [[4.9, 10.3], [37.4, 46.8], 649, [1.79, 1.64, 2.08, 3.0]],
             "L10s_b": [[15.9, 22.6], [63.5, 74.7], 332, [1.41, 1.41, 1.39, 1.49]],
             "L10s_c": [[32.6, 44.6], [79.1, 85.8], 148, [1.14, 1.61, 1.35, 1.38]],
             "TH": [[12.9, 20.8], [53.3, 68.8], 279, [1.86, 1.36, 2.01, 1.34]],
             "B1_top": [[55.8, 64.1], [81.3, 86.6], 1644, [1.12, 1.12, 1.14, 1.21]],
             "B1_d2s": [[43.1, 22.3], [72.7, 69.1], 139, [0.54, 0.42, 0.36, 0.75]],
             "B1_d2n": [[53.6, 41.7], [79.4, 74.8], 127, [0.82, 1.22, 0.7, 0.48]],
             "B1_s8": [[44.6, 21.1], [73.4, 62.2], 90, [0.63, 0.45, 0.43, 0.15]],
             "B1_s4": [[49.0, 38.0], [76.6, 68.2], 647, [0.8, 0.86, 0.64, 0.78]],
             "last_a": [[4.2, 3.0], [31.3, 25.8], 5292, [0.79, 0.61, 0.74, 0.7]],
             "last_b": [[15.2, 9.2], [60.5, 51.2], 1643, [0.65, 0.57, 0.58, 0.63]],
             "last_c": [[36.8, 27.8], [74.4, 64.2], 702, [0.76, 0.83, 0.65, 0.77]],
             "ONLY_turn": [[8.5, 7.9], [43.1, 42.0], 5449, [0.9, 0.85, 1.07, 0.91]],
             "ONLY_str": [[8.0, 7.2], [39.6, 39.7], 4475, [0.89, 0.97, 0.92, 0.8]],
             "ONLY_lap": [[9.7, 9.6], [46.0, 48.5], 5366, [1.05, 0.8, 1.07, 1.05]]}}
# 4〜6号艇が勝ったときの決まり手の割合(%、差し・まくり・まくり差し): [ふだん, 展示が左隣より0.10秒以上早いとき, その勝ち数]
XF_KIM = {"04": [[20, 34, 35], [13, 54, 24], 316], "05": [[13, 39, 37], [7, 53, 30], 161]}
XF_OFF = {"ex": (-0.015, -0.002, 0.003, 0.004, 0.006, 0.004), "turn": (-0.002, -0.004, -0.004, -0.003, 0.004, 0.010), "straight": (-0.094, -0.014, 0.018, 0.028, 0.031, 0.031)}   # 多摩川の枠のいつもの差(6艇平均との差、秒)
# 一覧の並び: (見出し, [(条件, XF の鍵)])
XF_LIST = {"04": [("来やすくなる", [("評価10%未満で、展示が平均より0.10秒以上早い", "F10_a"), ("評価10%未満で、展示が平均より0.08秒以上早い(穴の目印)", "F8_a"),
                               ("評価10%未満で、展示が左隣より0.10秒以上早く、平均STも早い", "L10s_a"), ("評価10〜25%で、展示が左隣より0.10秒以上早く、平均STも早い", "L10s_b"),
                               ("4〜6号艇で、小潮・潮位135cm以上のとき、展示が平均より0.04秒以上早い", "NT_f"), ("1号艇で、展示が単独で一番早い", "B1_top")]),
                  ("来にくくなる", [("1号艇で、展示が平均より0.04秒以上遅い", "B1_s4"), ("評価10%未満で、展示が一番遅い", "last_a"), ("評価10〜25%で、展示が一番遅い", "last_b")]),
                  ("1着はほとんど変わらない", [("評価10%未満で、展示が平均より0.04〜0.07秒早いだけ", "F47_a"), ("1号艇で、2号艇の展示が0.10秒以上早い", "B1_d2")])],
           "05": [("来やすくなる", [("評価10%未満で、展示が平均より0.10秒以上早い", "F10_a"), ("評価10%未満で、展示が左隣より0.10秒以上早く、平均STも早い", "L10s_a"),
                               ("評価10〜25%で、展示が左隣より0.10秒以上早く、平均STも早い", "L10s_b"), ("評価25〜55%で、展示が左隣より0.10秒以上早く、平均STも早い", "L10s_c"),
                               ("3〜6号艇で、展示・まわり足・直線が3つとも早い", "TH"), ("1号艇で、展示が単独で一番早い", "B1_top")]),
                  ("来にくくなる", [("1号艇で、2号艇の展示が0.10秒以上早く、平均STも2号艇が早い", "B1_d2s"), ("1号艇で、2号艇の展示が0.10秒以上早い(平均STは2号艇が早くない)", "B1_d2n"),
                               ("1号艇で、展示が平均より0.08秒以上遅い", "B1_s8"), ("1号艇で、展示が平均より0.04秒以上遅い", "B1_s4"),
                               ("評価25〜55%で、展示が一番遅い", "last_c"), ("評価10〜25%で、展示が一番遅い", "last_b"), ("評価10%未満で、展示が一番遅い", "last_a")]),
                  ("1着はほとんど変わらない", [("3〜6号艇で、まわり足だけ早い", "ONLY_turn"), ("3〜6号艇で、直線だけ早い", "ONLY_str"), ("3〜6号艇で、一周だけ早い", "ONLY_lap")])]}
EV_BADGE = {"風": "background:#1d4f7a;color:#e6f3ff", "穴": "background:#1d6b34;color:#e6ffec", "飛び注意": "background:#8a2a26;color:#ffe9e7", "重なり": "background:#fbbf24;color:#2a1c00"}
EV_HEADS = [('1着率<br><span style="font-weight:400">過去の倍率</span>', False), ('3連対率<br><span style="font-weight:400">過去の倍率</span>', False)]


def ev_rate(d, w1=EV_W1, w3=EV_W3):
    """展示前の評価。d: 番組表の6艇(枠順)。(1着の確率, 3連対の確率) を返す。材料が欠けていれば None"""
    g = lambda c: np.array([pd.to_numeric(x.get(c), errors="coerce") for x in d], dtype=float)
    nat, loc, mot, cls = g("nat_win"), g("loc_win"), g("motor_2r"), np.array([str(x.get("class")) for x in d])
    if np.isnan(nat).any() or np.isnan(mot).any():
        return None
    loc = np.where(np.nan_to_num(loc) > 0, loc, nat)
    cen, b1 = (lambda v: v - v.mean()), np.eye(6)[0]
    X = np.stack([np.eye(6)[k] for k in range(1, 6)] + [cen(nat), cen(loc), cen(mot) / 10] + [(cls == c).astype(float) for c in ("A1", "A2", "B2")]
                 + [cen(nat) * b1, b1 * (cls == "A1")], 1)
    s1 = X @ np.array(w1)
    p1 = np.exp(s1 - s1.max())
    return p1 / p1.sum(), 1 / (1 + np.exp(-(X @ np.array(w3[:-1]) + w3[-1])))


def ev_gap(s):
    """s: {艇: 値(大きいほど遅い)}。相手5艇の最速との差(マイナス=相手全員より速い)"""
    return {b: round(s[b] - min(v for k, v in s.items() if k != b), 6) for b in s}


def ev_band(p):
    return "a" if p < .10 else ("b" if p < .25 else ("c" if p < .55 else "d"))


def ev_judge04(d, ex):
    """平和島の6艇の判定。展示タイムが、6艇の平均より何秒早いかだけで決める(ほかのタイムは、記録がたまるまで使わない)"""
    six = range(1, 7)
    if not all(b in ex for b in six):
        return {}
    m = float(np.mean([ex[b] for b in six]))
    df = {b: round(ex[b] - m, 4) for b in six}
    lv = {b: 0 if g <= EV04_CUT[0] else (1 if g <= EV04_CUT[1] else (2 if g < EV04_CUT[2] else (3 if g < EV04_CUT[3] else 4))) for b, g in df.items()}
    rate = ev_rate(d, EV04_W1, EV04_W3)
    if rate is None:
        return {b: dict(lv=lv[b]) for b in six}
    out, fav = {}, int(np.argmax(rate[0])) + 1
    for b in six:
        p, q = float(rate[0][b - 1]), float(rate[1][b - 1])
        band = ev_band(p)
        mk = "穴" if band == "a" and lv[b] == 0 else ("飛び注意" if band == "d" and b == fav and lv[b] >= 3 else "")
        out[b] = dict(lv=lv[b], p=p, q=q, out=band == "d", mk=mk, e=EV04_TAB[band][lv[b]])
    return out


def ev_judge(d, ex, lap, turn, straight, st20=None, mo60=None, use=None):
    """多摩川の6艇の判定。{艇: dict(lv 0〜4 か None, 評価が出せれば e 過去の実績・out 外す率か・p/q 展示前の評価・mk 目印)}。6艇のタイムがそろわなければ空"""
    six = range(1, 7)
    if not all(b in ex and b in lap for b in six):
        return {}
    g0 = ev_gap({b: lap[b] + 9 * ex[b] for b in six})
    lv0 = {b: 0 if g <= EV_CUT[0] else (1 if g <= EV_CUT[1] else (2 if g < EV_CUT[2] else (3 if g < EV_CUT[3] else 4))) for b, g in g0.items()}
    rate = ev_rate(d) if d is not None else None
    if rate is None:
        return {b: dict(lv=lv0[b]) for b in six}
    lv4 = {}
    if all(b in turn and b in straight for b in six):
        g4 = ev_gap({b: EV_W4[0] * lap[b] + EV_W4[1] * ex[b] + EV_W4[2] * min(max(turn[b], 5.2), 7.3) + EV_W4[3] * straight[b] for b in six})
        lv4 = {b: sum(c < g for c in EV_CUT4) for b, g in g4.items()}
    out, fav = {}, int(np.argmax(rate[0])) + 1
    for b in six:
        p, q = float(rate[0][b - 1]), float(rate[1][b - 1])
        band = ev_band(p)
        lv = lv4.get(b) if band == "a" else lv0[b]
        mk = "" if lv is None else ("穴" if band == "a" and lv <= 1 else ("飛び注意" if band == "d" and b == fav and lv >= 3 else ""))
        out[b] = dict(lv=lv, p=p, q=q, out=band == "d", mk=mk, e=None if lv is None else EV_TAB[band][lv])
    # 人気薄の早い艇に、良い材料がいくつ重なっているか。3つ以上だと、はっきり来やすい
    st20, mo60, use = st20 or {}, mo60 or {}, use or {}
    exm = float(np.mean([ex[b] for b in six]))
    m2 = {b: float(pd.to_numeric(d[b - 1].get("motor_2r"), errors="coerce")) for b in six}
    mm, om = float(np.mean(list(m2.values()))), float(np.mean(list(mo60.values()))) if len(mo60) == 6 else None
    for b in six:
        v, fast = out[b], round(ex[b] - exm, 4) <= -.04
        if v["lv"] is None or v["p"] >= .25 or not (v["lv"] <= 1 or (v["p"] < .10 and v["lv"] == 2 and fast)):
            continue
        good = [b > 1 and out[b - 1]["lv"] is not None and out[b - 1]["lv"] >= 3,
                b > 1 and b in st20 and b - 1 in st20 and round(st20[b] - st20[b - 1], 4) <= -.02,
                om is not None and round(m2[b] - mm, 2) >= 5 and mo60[b] - om > .016,
                b in use and use[b] <= -.04,
                b != fav and round(ex[fav] - exm, 4) >= .04]
        n = sum(good)
        if v["lv"] == 2:      # 判定は普通でも、展示タイムが早くて材料が3つ以上なら、穴の目印を付ける
            if n >= 3:
                v.update(good=good, mk="穴", e=EV_MAT["p"])
        else:
            v.update(good=good, e=EV_MAT["a" if v["p"] < .10 else "b"][int(n >= 3)])
    return out


def ex_hits(venue, ev, ex, turn, straight, st20, tide):
    """このレースに当てはまる検証結果。[(艇, 当てはまったこと, XF の鍵, 対象の艇の説明)]。展示の判定だけでは言い切れていない条件に絞ってある"""
    six = range(1, 7)
    if not (all(b in ex for b in six) and all("p" in (ev.get(b) or {}) for b in six)):
        return []
    m, out = float(np.mean([ex[b] for b in six])), []
    d = {b: round(ex[b] - m, 4) for b in six}
    left = {b: round(ex[b] - ex[b - 1], 3) for b in range(2, 7)}
    st_ = {b: round(float(np.round(st20[b], 3) - np.round(st20[b - 1], 3)), 4) for b in range(2, 7) if b in st20 and b - 1 in st20}
    fast3 = set()
    if venue == "05" and all(b in turn and b in straight for b in six):
        v = {"ex": ex, "turn": {b: min(max(turn[b], 5.2), 7.3) for b in six}, "straight": straight}
        r = {k: {b: round(x[b] - float(np.mean([x[c] for c in six])) - XF_OFF[k][b - 1], 4) for b in six} for k, x in v.items()}
        fast3 = {b for b in range(3, 7) if r["ex"][b] <= -.03 and r["turn"][b] <= -.12 and r["straight"][b] <= -.06}
    tn = str(tide or "").split(" ")
    neap = venue == "04" and len(tn) == 2 and tn[0] == "小潮" and float(tn[1].replace("cm", "")) >= 135
    lab = {"a": "評価10%未満", "b": "評価10〜25%", "c": "評価25〜55%"}
    for b in six:
        k, n0 = ev_band(ev[b]["p"]), len(out)
        if k == "a" and d[b] <= -.10:
            out.append((b, f"展示が6艇の平均より{-d[b]:.2f}秒早い", "F10_a", lab["a"]))
        if b > 1 and left[b] <= -.10 and st_.get(b, 0) < 0 and f"L10s_{k}" in XF[venue]:
            out.append((b, f"展示が左隣より{-left[b]:.2f}秒早く、平均STも早い", f"L10s_{k}", lab[k]))
        if b in fast3:
            out.append((b, "展示・まわり足・直線が3つとも早い", "TH", "3〜6号艇"))
        if neap and b >= 4 and d[b] <= -.04:
            out.append((b, f"小潮で潮位{tn[1]}、展示が平均より{-d[b]:.2f}秒早い", "NT_f", "4〜6号艇"))
        if venue == "05" and b == 1:
            if left[2] <= -.10 and 2 in st_:
                out.append((1, f"2号艇の展示が{-left[2]:.2f}秒早" + ("く、平均STも2号艇が早い" if st_[2] < 0 else "い(平均STは2号艇が早くない)"), "B1_d2s" if st_[2] < 0 else "B1_d2n", "1号艇"))
            if d[1] >= .08:
                out.append((1, f"展示が6艇の平均より{d[1]:.2f}秒遅い", "B1_s8", "1号艇"))
        if venue == "05" and k == "c" and len(out) == n0 and ex[b] == max(ex.values()) > min(ex.values()):
            out.append((b, "展示が6艇で一番遅い", "last_c", lab["c"]))
    return out


def ev_way(e, out=False):
    """動いたのは 1着か、2・3着か。3連対は1着を含むので、1着の分と2・3着の分に分けて見る。(言葉, 2・3着の評価%, 2・3着の実績%)。ほとんど変わらなければ言葉は空"""
    (a0, a1), (c0, c1) = e[0], e[1]
    r1, r3 = round(a1 / a0, 2), round(c1 / c0, 2)
    moved = (r1 >= 1.1 or r1 < .9) if out else (r1 >= 1.1 or r1 < .9 or r3 >= 1.05 or r3 <= .95)
    if out:      # 外す率 → 来る率
        a0, a1, c0, c1 = 100 - a0, 100 - a1, 100 - c0, 100 - c1
    d1, d3, w = a1 - a0, c1 - c0, ""
    if moved and d3 > 0 and d1 > -.5:
        w = "1着が上がる" if d1 >= .75 * d3 else ("2・3着が上がる" if d1 < .25 * d3 else "両方上がる")
    elif moved and d1 < 0:
        w = "1着が下がる" if -d3 <= .5 * -d1 and c1 / c0 >= .9 else "3着以内も下がる"
    return w, c0 - a0, c1 - a1


def xf_way(e):
    w, p, q = ev_way(e)
    n = "" if w.startswith("3着") else f'<span style="color:#8b97a8;display:inline-block;white-space:nowrap">(2・3着は {p:.1f}→{q:.1f}%)</span>'
    return f'<br><span style="font-size:.78rem"><b>{w or "どちらもほぼ同じ"}</b>{n}</span>'


def xf_cell(e):
    return f'{ev_x(e)}<br><span style="font-size:.7rem;color:#8b97a8">{e[0]:.1f}→{e[1]:.1f}%</span>'


def ev_badge(mk):
    return f'<span style="display:inline-block;padding:0 7px;line-height:20px;vertical-align:middle;border-radius:6px;box-shadow:0 0 0 1px rgba(255,255,255,.45);font-weight:700;font-size:.76rem;{EV_BADGE[mk]}">{mk}</span>'


def ev_in(e, out):
    """評価55%以上の艇の表は「外す率」なので、画面に出す前に、来る率に直す"""
    return [100 - x for x in e] if out else e


def ev_x(e, fav=False):
    """過去の倍率。来やすい向きは緑、来にくい向きは赤。fav: 評価55%以上の艇は、もとの率が高くて倍率が動きにくいので、0.9倍以下で赤"""
    v = e[1] / e[0]
    return f'<span style="{"color:#7ee29a;font-weight:700" if v >= 1.2 else ("color:#ff9a93;font-weight:700" if v <= (.9 if fav else .8) else "")}">{v:.1f}倍</span>'


def ev_cells(v, note=""):
    """表のセル。判定・1着率・3連対率の3列。note: 風の目印が付く艇に出す小さい字"""
    if not v or v["lv"] is None:
        return [("—", "l", "")] + [("—", "", "")] * 2
    lab, stl = LV[v["lv"]]
    way = ev_way(v["e"], v["out"])[0] if "e" in v and (v["lv"] != 2 or v["mk"]) else ""
    sub = ([way.replace("2・3着が", "2・3着が<br>").replace("3着以内も", "3着以内も<br>")] if way else []) + ([f'良い材料 {sum(v["good"])}つ'] if v.get("good") else []) + ([note] if note else [])
    sub = "".join(f'<br><span style="font-size:.7rem;font-weight:{700 if x.startswith("良い") and sum(v["good"]) >= 3 else 400}">{x}</span>' for x in sub)
    if "e" not in v:
        return [(lab + sub, "l", stl), ("—", "", ""), ("—", "", "")]
    sm = '<br><span style="font-size:.7rem;font-weight:400;color:#8b97a8">'
    return [((ev_badge(v["mk"]) + "<br>" if v["mk"] else "") + lab + sub, "l", stl)] + [
        (f'{ev_x(e, v["out"])}{sm}{e[0]:.1f}→{e[1]:.1f}%</span>{sm}評価 {v[k] * 100:.0f}%</span>', "", "") for j, k in ((0, "p"), (1, "q")) for e in [ev_in(v["e"][j], v["out"])]]


_ex, _lap, _turn, _str = _ori_col("exhibit"), _ori_col("lap"), _ori_col("turn"), _ori_col("straight")
def mz_eff(mz, rate):
    """前付けだけの、過去の倍率のもと。{艇: [[1着の評価, 実際], [3連対の評価, 実際], 艇数]}"""
    if not mz or rate is None:
        return {}
    mv = [m["b"] for m in mz]
    key = {b: "1" if b == 1 else f'{b}{"m" if b in mv else ("p" if b < max(mv) else "s")}' for b in range(1, 7)}
    return {b: next(x[1:] for x in MZ_TAB[key[b]] if rate[0][b - 1] < x[0]) for b in key}


def mz_lv(e):
    """前付けの判定(LV の番号)。1着の倍率(画面に出る小数1けた)で決める"""
    v = round(e[0][1] / e[0][0], 1)
    return 0 if v >= 1.5 else (1 if v >= 1.2 else (2 if v > .8 else (3 if v > .7 else 4)))


def mz_x(v):
    v = round(v, 1)
    return f'<span style="{"color:#7ee29a;font-weight:700" if v >= 1.2 else ("color:#ff9a93;font-weight:700" if v <= .8 else "")}">{v:.1f}倍</span>'


def mz_join(cs, v, e, own):
    """展示の判定の3列に、前付けの倍率もかけた「前付け込み」を足す。前付けの判定が普通の艇には出さない。own: 前付けする本人か"""
    if not e or mz_lv(e) == 2 or not v or v["lv"] is None or "e" not in v:
        return cs
    out = cs[:1]
    for j in (0, 1):
        p, q = ev_in(v["e"][j], v["out"])
        out.append((f'{cs[j + 1][0]}<br><span style="font-size:.7rem;font-weight:400;color:#c9a9f5">前付け込み</span><br>{mz_x((q / p) ** (MZ_SELF if own else 1) * e[j][1] / e[j][0])}', *cs[j + 1][1:]))
    return out


def mz_card(mz, rate):
    """前付け注意のカード。朝の時点で決まり、展示が出ても変わらない。rate: 展示前の評価(1着, 3連対)"""
    sm, od, mv, eff = '<br><span style="font-size:.7rem;font-weight:400;color:#8b97a8">', mz_order(mz), [m["b"] for m in mz], mz_eff(mz, rate)
    who = "".join(f'<div>{chip(m["b"])} <b>{m["name"]}</b>　外枠(4〜6号艇)で前付け: 過去1年の{m["n"]}走中<b>{m["h"]}走</b>({m["h"] / m["n"] * 100:.0f}%)'
                  f'<br>今回も前付けする見込み <b>{m["pr"]}%</b>、予想進入のコースに入る見込み <b>{m["pc"]}%</b></div>' for m in mz)
    ln = lambda t, o: f'<span style="text-align:left;color:#9fb0c6">{t}</span>' + "".join(
        f'<span style="padding:5px 0;border-radius:8px;{"background:#5b2f91" if b in mv else ""}">{chip(b)}</span>' for b in o)
    lane = ('<div style="display:grid;grid-template-columns:5em repeat(6,minmax(0,1fr));gap:4px 2px;align-items:center;text-align:center;font-size:.8rem;max-width:520px;margin:10px 0">'
            '<span></span>' + "".join(f'<span style="color:#8b97a8;font-size:.7rem">{c}コース</span>' for c in range(1, 7)) + ln("枠どおり", range(1, 7)) + ln("<b style=\"color:#e8edf5\">予想進入</b>", od) + "</div>")
    rows = []
    for b, e in eff.items():
        c, lv = od.index(b) + 1, mz_lv(e)
        way = "" if lv == 2 else ("1着だけ上がる" if lv < 2 and e[1][1] / e[1][0] < 1.05 else ev_way(e)[0])
        rows.append([(chip(b), "l", ""), (f"<b>{b}→{c}コース</b>" if c != b else f"{c}コース", "l", ""),
                     (LV[lv][0] + (f'<br><span style="font-size:.7rem;font-weight:400">{way.replace("3着以内も", "3着以内も<br>").replace("1着だけ", "1着だけ<br>")}</span>' if way else ""), "l", LV[lv][1])]
                    + [(f'{mz_x(x[1] / x[0])}{sm}{x[0]:.1f}→{x[1]:.1f}%</span>{sm}評価 {rate[j][b - 1] * 100:.0f}%</span>', "", "") for j, x in enumerate(e[:2])])
    out = f'<div class="card"><h4>{mz_badge("前付け注意")}</h4><div style="font-size:.85rem;line-height:1.7">{who}</div>{lane}'
    if rows:
        out += '<div style="max-width:640px">' + html_table([("艇", True), ("予想進入", True), ("前付けの<br>判定", True), *EV_HEADS], rows).replace('class="wrap"', 'class="wrap evt"', 1) + "</div>"
    return out + ('<div style="font-size:.8rem;line-height:1.6">' + ("前付けだけの判定なので、展示が出ても変わりません。展示と合わせた倍率は、下の「展示の判定」の表に<b>「前付け込み」</b>で出ます。" if rows else "評価の材料がそろわない艇(欠場など)があるので、前付けの判定は出していません。")
                  + '出走表の1着率は、枠どおりの進入で計算したままです。前付けがあると、<b>1号艇は高めに出ています</b>。</div></div>')


_mz, _mze = MZ[int(race)], {}
if _mz:
    _mzp = [bent.get((venue, race, b)) or {} for b in range(1, 7)]
    _mzq = ev_rate(_mzp) if venue == "05" else ev_rate(_mzp, EV04_W1, EV04_W3)
    _mze = mz_eff(_mz, _mzq)
    st.markdown(mz_card(_mz, _mzq), unsafe_allow_html=True)
    fold_note("前付け: 外枠の艇が、スタート前に2コース以上内へ入ることです。過去1年、外枠(4〜6号艇)の半分以上で前付けした選手がいるときに出します。4号艇は率が80%未満だとあまり前付けしないので、80%以上のときだけです。",
              f"出したレースの91%で、実際に前付けがありました(全国の過去3年、4,231レース。平和島・多摩川の307レースでも91%)。ほかにも、ふだんは前付けしない選手がすることがあり、それは読めません。",
              "予想進入: その選手が過去1年の前付けで、一番多く入ったコースへ入り、ほかの艇が1つずつ外へ出る並びです。1コースまで入ることも、3・4コースまでのこともあります。スタート展示の進入も見てください。",
              "前付けの判定: 前付けだけで、1着が評価の何倍になるかを5段階にしたもの。1.5倍以上は「大バフ」、1.2倍以上は「バフ」、0.8倍以下は「デバフ」、0.7倍以下は「大デバフ」。色は「展示の判定」と同じです。予想の確率には入れていない、独立した目安です。",
              "過去の倍率: 前付けしそうな選手がいた全国のレースで、評価の高さも近い艇が、展示前の評価(枠・級別・勝率・モーター)の何倍来たか。「67.4→53.2%」は、評価の平均と、実際に来た率。「評価」は、この艇の展示前の評価です。「1着だけ上がる」は、3連対率はほとんど変わらず、1着が増えて2・3着が減る艇です。",
              "前付け込み: 前付けの倍率と、展示の判定の倍率をかけたものです。前付けと展示は別々に効いていて、過去のレースでも、かけた倍率と実際がほぼ同じでした(展示は展示タイムで確かめました)。前付けする本人だけは、展示の効き方がふだんの6割ほどだったので、弱めてかけています。前付けの判定が普通の艇には出しません。",
              label="前付け注意の見方")
_ORI_ADJ = venue == "05"
st.markdown("**オリジナル展示(展示航走のタイム)**")
_wm = P.wind_mark(venue, race, date_iso)
if _wm:
    st.markdown(f'<div style="font-size:.85rem;margin:0 0 4px">{ev_badge("風")} {_wnow[1]}の風 {_wnow[0]:.0f}m: <b>{_wm[3]}</b>。過去の同じ風での1着は、'
                + "、".join(f"{n} {x:.1f}→{y:.1f}%" for n, x, y in _wm[5]) + "</div>", unsafe_allow_html=True)
if not _lap and (_ORI_ADJ or len(_ex) < 6):
    st.caption("まだ取り込まれていません。上の「このレースの展示タイムを取り込む」で、展示タイムと一緒に取り込みます(公式サイトに出たあと)。")
else:
    if not _lap:   # 平和島の判定は展示タイムだけで決まるので、一周などが無くても表を出す
        st.caption("一周・まわり足・直線は、まだ出ていないか、過去の日なので取れません(平和島のサイトには、その日の分しか出ません)。展示の判定は、展示タイムだけで出しています。")
    _lm = float(np.mean(list(_lap.values()))) if _lap else 0.0
    _prog = [bent.get((venue, race, b)) or {} for b in range(1, 7)]
    _ev = ev_judge(_prog, _ex, _lap, _turn, _str, _ori_col("f20_st"), _ori_col("mo60"), _ori_col("ex_use")) if _ORI_ADJ else ev_judge04(_prog, _ex)
    _ana = [b for b, v in _ev.items() if v.get("mk") == "穴"]
    if _ORI_ADJ and _ana and any(v.get("mk") == "飛び注意" for v in _ev.values()):
        _k = EV_TAB["k"]
        st.markdown(f'<div style="font-size:.85rem;margin:0 0 4px">{ev_badge("重なり")} 本命の飛び注意と、穴({"".join(chip(b) for b in _ana)})がそろっています。過去の同じ形で、穴の艇は '
                    f'1着 {ev_x(_k[0])}({_k[0][0]:.1f}→{_k[0][1]:.1f}%)、3連対 {ev_x(_k[1])}({_k[1][0]:.1f}→{_k[1][1]:.1f}%)</div>', unsafe_allow_html=True)
    oh = [("艇", True), ("選手", True), ("展示の判定", True), *EV_HEADS, ("展示タイム", False), ("一周", False), ("一周 枠補正の差", False),
          ("まわり足", False), ("直線", False)] + ([("一周+直線 いつもとの差", False)] if _ORI_ADJ else [])
    orows = []
    for _, x in bb.iterrows():
        b = int(x.boat)
        lap_d = lap_diff_cell(_lap[b] - _lm, b) if b in _lap else ("—", "", "")
        row = [(chip(b), "l", ""), (str(x["name"]), "l", ""), *mz_join(ev_cells(_ev.get(b), _wm[2] if _wm and b in _wm[4] else ""), _ev.get(b), _mze.get(b), b in [m["b"] for m in _mz]),
               (num(_ex.get(b), "{:.2f}"), "", _rank_style(_ex, b)), (num(_lap.get(b), "{:.2f}"), "", RAW), lap_d,
               (num(_turn.get(b), "{:.2f}"), "", RAW), (num(_str.get(b), "{:.2f}"), "", RAW)]
        if _ORI_ADJ:
            ol, os_ = x.get("ori_lap"), x.get("ori_str")
            if ol is None or pd.isna(ol):
                row.append(("—", "", ""))
            else:
                v = ol + os_
                dw, dt = float(x.win) - float(x.get("win0", x.win)), float(x.top3) - float(x.get("top30", x.top3))
                row.append((f'{v:+.2f}{SUB}予想への反映: 1着 {dw:+.1f} / 3連対 {dt:+.1f}pt</span>'
                            f'{SUB}一周 {ol:+.2f} / 直線 {os_:+.2f}</span>', "", ""))
        orows.append(row)
    st.markdown(html_table(oh, orows).replace('class="wrap"', 'class="wrap evt"', 1), unsafe_allow_html=True)   # evt: スマホで3連対率まで見えるよう余白を詰める
    _gd = [(b, v["good"]) for b, v in _ev.items() if v.get("good")]
    if _gd:   # 良い材料の内訳(多摩川)
        st.markdown('<div style="font-size:.85rem;margin:2px 0 4px"><b>良い材料の内訳</b>(評価25%未満で、展示が早い艇)</div>'
                    + html_table([("艇", True), ("数", False)] + [(x, False) for x in EV_GOOD],
                                 [[(chip(b), "l", ""), (f"{sum(g)}つ", "", "color:#7ee29a;font-weight:700" if sum(g) >= 3 else "")]
                                  + [("○", "", "color:#7ee29a;font-weight:700") if x else ("—", "", "color:#5b6675") for x in g] for b, g in _gd]).replace('class="wrap"', 'class="wrap evt evg"', 1), unsafe_allow_html=True)
    _xs = ex_hits(venue, _ev, _ex, _turn, _str, _ori_col("f20_st"), r.tide)
    if _ev:
        if _xs:
            _xr = []
            for b, tx, k, who in _xs:
                e, sm = XF[venue][k], '<br><span style="font-size:.7rem;color:#8b97a8">'
                if k.startswith("L10s") and b >= 4:
                    tx += f'{sm}勝つときは まくりが多い({XF_KIM[venue][1][1]}%、ふだんは{XF_KIM[venue][0][1]}%)</span>'
                _xr.append([(chip(b), "l", ""), (f"{tx}{xf_way(e)}{sm}過去 {e[2]:,}艇({who})</span>", "l", ""), (xf_cell(e[0]), "", ""), (xf_cell(e[1]), "", "")])
            st.markdown('<div style="font-size:.85rem;margin:2px 0 4px"><b>このレースに当てはまる検証結果</b></div>'
                        + html_table([("艇", True), ("当てはまったこと", True), *EV_HEADS], _xr).replace('class="wrap"', 'class="wrap evt evx"', 1), unsafe_allow_html=True)
        else:
            st.caption("このレースに当てはまる検証結果: なし(ほかの条件は、下の「展示の検証結果の一覧」)")
    fold_note("単位は秒(小さいほど速い)。展示タイムは、一番速い艇を緑、一番遅い艇を黄色。"
               "一周・まわり足・直線の生のタイムは、1号艇が内側を回るぶん速く出るなど枠で差があるので、色分けしていません(灰色)。一周の速さをくらべるときは「枠補正の差」を見てください。",
               *(["展示の判定: 一周タイム+展示タイム×9 を、相手5艇の最速と比べて5段階にしたもの(大バフ > バフ > 普通 > デバフ > 大デバフ)。0.4秒以上速いと「大バフ」、最速なら「バフ」、0.7秒以上遅いと「デバフ」、1.5秒以上は「大デバフ」。背景の色は、緑が速い、黄と赤が遅い。"
                  "予想の確率には入れていない、独立した目安です。"
                  "評価10%未満の艇だけは、展示タイムを中心に、一周・直線・まわり足の4つを合わせて判定します(過去の検証で、人気薄はこのほうが選び分けられたため)。",
                  "目印: 穴 = 展示前の1着の評価が10%未満で、判定がバフ以上の艇。判定が普通でも、展示タイムが6艇の平均より0.04秒以上早く、良い材料が3つ以上なら付けます。飛び注意 = 評価55%以上の本命で、判定がデバフ以下の艇。重なり = 同じレースに両方あるとき。",
                  "良い材料: ①左隣が遅い(1つ内側の艇の判定がデバフ以下) ②平均STが左隣より0.02秒以上早い ③モーターが良い(2連率が6艇の平均より5ポイント以上高く、選手の実力を引いた直近60走の成績も良い) ④展示タイムが本人のいつもより0.04秒以上早い ⑤本命の展示タイムが6艇の平均より0.04秒以上遅い。",
                  f"穴の艇の1着は、過去3年で、良い材料が2つ以下なら{EV_MAT['a'][0][0][1]}%、3つ以上なら{EV_MAT['a'][1][0][1]}%でした({EV_MAT['a'][1][2]}艇。4つの時期に分けても同じ向き)。倍率も、この2つに分けています。",
                  "過去の倍率: 展示前の評価(枠・級別・勝率・モーターだけ)が同じくらいで、判定も同じだった艇が、評価の何倍来たか(多摩川の過去3年、6,893レース)。1着と3連対は、評価も実績も別々に計算しています。"
                  "評価55%以上の艇は、もとの率が高いので倍率は小さくしか動きません。そのため、ほかの艇は0.8倍以下で赤にするところを、0.9倍以下で赤にしています。評価55%以上の「大デバフ」は59艇だけなので、目安です。",
                  "風の目印: 南・南東の風が3m以上なら1号艇に有利、北西〜東の風が4m以上なら1号艇に注意。"] if _ORI_ADJ else
                 ["展示の判定: 展示タイムを、6艇の平均と比べて5段階にしたもの。0.08秒以上早いと「大バフ」、0.04秒以上早いと「バフ」、0.04秒以上遅いと「デバフ」、0.08秒以上遅いと「大デバフ」。背景の色は、緑が速い、黄と赤が遅い。"
                  "予想の確率には入れていない、独立した目安です。一周・まわり足・直線は、平和島の記録がたまるまで、判定に入れていません。",
                  f"目印: 穴 = 展示前の1着の評価が10%未満で、展示タイムが0.08秒以上早い艇。平和島の人気薄は、0.04〜0.07秒早いだけでは{EV04_TAB['a'][1][0][1]}%とほとんど変わらず、0.08秒以上で{EV04_TAB['a'][0][0][1]}%に上がるので、ほかの場より境を厳しくしています。飛び注意 = 評価55%以上の本命で、判定がデバフ以下の艇。",
                  "過去の倍率: 展示前の評価(枠・級別・勝率・モーターだけ)が同じくらいで、判定も同じだった艇が、評価の何倍来たか(平和島の過去3年、6,572レース)。1着と3連対は、評価も実績も別々に計算しています。"
                  "評価55%以上の艇は、もとの率が高いので倍率は小さくしか動きません。そのため、ほかの艇は0.8倍以下で赤にするところを、0.9倍以下で赤にしています。評価55%以上のデバフと大デバフは、艇数が少ないので合わせています(222艇)。",
                  "風の目印: 北・北東の風が3m以上なら、5・6号艇に注意。"]),
               "1着が上がる・両方上がる・2・3着が上がる: 3連対率は1着も含むので、1着の分と2・3着の分に分けて、どちらが増えたかを見たものです。"
               "3連対率が増えた分の4分の3以上が1着なら「1着が上がる」、4分の1未満なら「2・3着が上がる」、その間は「両方上がる」。"
               "下がるときは、1着が減った分の半分以上が2・3着に残り、3連対率の下がり方が1割までなら「1着が下がる」(2・3着には残りやすい)、そうでなければ「3着以内も下がる」。"
               "展示の判定が普通の艇(穴の目印が付く艇は除く)と、ほとんど変わらない艇には出しません。",
               "このレースに当てはまる検証結果: 展示についてこれまでに調べた条件のうち、展示の判定だけでは言い切れていないものを、条件に合う艇にだけ出します。予想の確率には入れていません。"
               "判定の倍率や、ほかの行と重なる部分があるので、倍率どうしをかけ合わせないでください。",
               "風の数字: 2021年3月〜2026年12月に、展示のころの風が同じだったレースでの、展示前の評価と、実際の1着率です。発走までに風が変わることもあります。",
               "倍率の下の小さい字: 「5.0→9.2%」は、展示前の評価の平均と、実際に来た率。「評価」は、この艇の展示前の評価で、上の出走表の確率(展示も使った予想)とは別の数字です。",
               "一周 枠補正の差: 一周の「レース平均との差」(小さい字)から、その枠のいつもの差(1号艇 -0.35、2号艇 -0.07、3号艇 +0.06、4号艇 +0.10、5・6号艇 +0.13)を引いた値。"
               "マイナスが速い。±0.2秒以内は誤差の範囲です。一周だけを平均と比べた値なので、展示タイムも入れて最速の艇と比べる「展示の判定」とは、逆の向きになることがあります。"
               + ("そのとき1着は、過去の成績では「展示の判定」のほうが合っていました。" if _ORI_ADJ else "") +
               "※平和島の基準は多摩川の値を仮に使っています。",
               ("一周+直線 いつもとの差: 一周・直線それぞれを、平均との差から「この枠のいつもの差」と「本人の直近30走のいつもの差」を引いた値の合計。"
                  "マイナスが、いつもより速い。過去3年では、約6割の艇が±0.25秒以内です。この値で1着・2着・3着の確率を補正しています(過去3年の検証で改善)。"
                  "「予想への反映」は、この補正で、上の出走表の1着率・3連対率が何ポイント動いたか(補正なしとの差)。他の艇が速い・遅いことでも動きます。"
                  "まわり足は、この補正には使っていません(展示の判定で、人気薄を見るときだけ使います)。"
                  if _ORI_ADJ else "平和島は、データがたまるまで、予想の補正には使わず表示だけです。"), label="オリジナル展示の見方")

with st.expander(f"📊 展示の検証結果の一覧({NAMES[venue]})"):
    st.caption(f"過去3年の{'平和島6,572' if venue == '04' else '多摩川6,893'}レースで、展示前の評価(枠・級別・勝率・モーター)と、実際に来た率を比べたものです。「時期ごと」は、3年を4つに分けた1着の倍率(古い順)。4つとも同じ向きなら、安定しています。")
    for _h, _rows in XF_LIST[venue]:
        st.markdown(f'<div style="font-size:.85rem;margin:2px 0 4px"><b>{_h}</b></div>'
                    + html_table([("条件", True), *EV_HEADS, ("艇数", False), ("時期ごと", False)],
                                 [[(t + xf_way(e), "l", ""), (xf_cell(e[0]), "", ""), (xf_cell(e[1]), "", ""), (f"{e[2]:,}", "", ""), (" / ".join(f"{x:.1f}" for x in e[3]), "", "")]
                                  for t, k in _rows for e in [XF[venue][k]]]).replace('class="wrap"', 'class="wrap evt evx evl"', 1), unsafe_allow_html=True)
    _k0, _k1, _kn = XF_KIM[venue]
    st.markdown('<div style="font-size:.85rem;margin:2px 0 4px"><b>4〜6号艇が勝ったときの決まり手</b></div>'
                + html_table([("そのときの展示", True), ("差し", False), ("まくり", False), ("まくり差し", False)],
                             [[("ふだん", "l", "")] + [(f"{x}%", "", "") for x in _k0], [(f"左隣より0.10秒以上早い({_kn}勝)", "l", "")] + [(f"{x}%", "", "font-weight:700" if i == 1 else "") for i, x in enumerate(_k1)]]).replace('class="wrap"', 'class="wrap evt evx"', 1), unsafe_allow_html=True)

# 展示タイムの「平均からの差」による確率の変動(折りたたみ。開いたときだけ計算する)
_sx = st.expander("展示タイムの「平均からの差」による、確率の変動(各艇の展示タイムを、平均より速く/遅くしたときの1着率・3連対率)",
                  key=f"sensx_{race}", on_change="rerun")
if getattr(_sx, "open", True):
    with _sx:
        sens, cur = sensitivity(date_iso, venue, race, merged_before(date_iso, venue), data_stamp())
        which = st.radio("見る確率", ["1着率", "3連対率"], horizontal=True, key=f"sensw_{race}", label_visibility="collapsed")
        j = 0 if which == "1着率" else 1
        sh = [("艇", True)] + ([("いまの差(秒)", False)] if cur else []) + [(("±0.00(平均)" if g == 0 else f"{g:+.2f}"), False) for g in GAPS]
        srows = []
        for k in range(1, 7):
            v0 = sens[(k, 0.0)][j]
            row = [(chip(k), "l", "")]
            if cur:
                row.append((f"{cur[k - 1]:+.3f}", "", "color:#9fb0c6"))
            for g in GAPS:
                v = sens[(k, g)][j]
                row.append((f'{v:.1f}<span style="color:#8b97a8;font-size:.7rem"> ({v - v0:+.1f})</span>', "", "background:rgba(34,211,238,.10)" if g == 0 else shade(v, 100 if j else 60)))
            srows.append(row)
        st.markdown(html_table(sh, srows), unsafe_allow_html=True)
        st.caption("列の「+0.04」は、その艇の展示タイムが、そのレースの平均より0.04秒速い場合です(−は遅い場合)。1艇だけを動かし、ほかの艇は今の値のままです。"
                   + ("" if cur else " ※展示タイム未取得のため、全艇が同じタイムの状態を基準にしています。") + " 括弧の中は、平均と同じ場合との差(ポイント)です。")

g1, g2 = st.columns(2)
with g1:
    _mx = B[B.race == r.race].win.max()
    _md = "—" if pd.isna(r.mando) else (f'<span style="color:#f0b429">{int(r.mando)}%(出やすい)</span>' if r.mando >= 25 else f"{int(r.mando)}%")
    st.markdown(f'<div class="card"><h4>決まり手の確率(%)</h4>{kim_bar(r)}<p style="font-size:.8rem;margin:0">型 <b style="{kata(_mx)[1]}">{kata(_mx)[0]}</b>　万舟 <b>{_md}</b>'
                f'<br>逃げやすいスリットになる確率(平均STからの予想・1着率には不使用) <b>{num(r.get("p_slit"))}%</b></p></div>', unsafe_allow_html=True)
    if int(race) in KMX:
        st.markdown(kim_split_card(venue, *KMX[int(race)]), unsafe_allow_html=True)
        _S = KX_SEC[venue]
        fold_note("確率: アプリの1着の確率を、「その艇が勝つなら、どの決まり手か」で分けたものです。1艇の3つを足すと、ほぼその艇の1着の確率になります(残りは抜き・恵まれ)。表を縦に足すと、上の棒の差し・まくり・まくり差しと合います。",
                  "使っている材料: 選手ごとの差し率・まくり率・まくり差し率と、1号艇の差され率・まくられ率・まくり差され率、内側の艇のまくり率、6艇の展示タイム・平均ST・勝率、級別、場。全国24場の約17万レースから、効き方を決めています。",
                  "差しは選手の率で、まくりは展示タイムで大きく動きます。1号艇の差され率と2号艇の差し率がどちらも高いとき、2号艇の差しは全国で16.5%、どちらも低いときは3.4%でした。",
                  f"ふだんの何倍: {NAMES[venue]}の過去3年の率とくらべた値です(2号艇の差し {KX_USUAL[venue][2][0]:.1f}%、3号艇のまくり {KX_USUAL[venue][3][1]:.1f}% など)。1.5倍以上は緑、0.6倍以下は灰色。「—」は、ほとんど起きない形です。",
                  "1号艇の2着: その形で決まったときに、1号艇が2着だった割合(" + NAMES[venue] + "の過去3年)。" + "、".join(f"{b}号艇 " + "・".join(f"{k}{x}%" for k, x in zip(KIM3, _S[b]) if x) for b in range(2, 7)) + "。",
                  "当たりやすさ: 両場の過去7,949レースでは、2〜6号艇の差し・まくり・まくり差しで決まったレースの60%が、表で確率の高い3つのどれかでした。確率が30%以上と出たときは、実際は25%ほどでした。20%台までは、ほぼ確率どおりです。",
                  "抜き・恵まれは予想できないので、表に入れていません。", label="艇ごとの決まり手の見方")
with g2:
    tt = T[T.rid == r.rid].sort_values("rank").head(5)
    has_up = "up" in tt.columns and r.venue == "05"
    rows = [[(str(int(x["rank"])), "l", ""), (combo_html(x.combo), "l", ""), (num(x.prob, "{:.2f}"), "", shade(x.prob, 10))]
            + ([up_cell(x.get("up"), x.prob)] if has_up else []) for _, x in tt.iterrows()]
    heads = [("順位", True), ("出目", True), ("確率(%)", False)] + ([("展示", False)] if has_up else [])
    extra = ""
    if has_up and "up" in TA.columns:
        ta5 = TA[(TA.rid == r.rid) & (TA["rank"] > 5) & (TA.up >= UP_HI) & (TA.prob >= UP_MINP)].sort_values("rank")
        if len(ta5):
            extra = ('<div style="font-size:.8rem;margin-top:6px">上位5以外の展示↑: '
                     + "、".join(f'{combo_html(c)} {p:.1f}%(×{u:.2f})' for c, p, u in zip(ta5.combo, ta5.prob, ta5.up)) + "</div>")
    st.markdown('<div class="card"><h4>3連単の確率 上位5通り</h4>' + html_table(heads, rows) + extra + "</div>", unsafe_allow_html=True)
    if has_up:
        fold_note("展示↑: オリジナル展示の補正で確率が1.2倍以上になった目(確率2%以上)。"
             "過去の検証では回収率106%(確定オッズ、95%の範囲91〜124%)。展示↓(0.8倍以下)は60%。買いの推奨ではありません。", label="展示↑・↓とは")

_pw = {int(x.boat): float(x.win) for _, x in bb.iterrows()}
_nm = {int(x.boat): str(x["name"]) for _, x in bb.iterrows()}
# 展開予想と4分類のカード(差し・捲り・捲り差し)は、横にスワイプして切り替える(スクロールスナップ)
_cards = [tenkai_card(_t, _reg, _nm)] + [pair_card(_cfg, _reg, _nm, _t, _pw) for _cfg in PAIRS]
_slides = "".join(f'<div style="flex:0 0 100%;scroll-snap-align:start;box-sizing:border-box;padding-right:2px">{c}</div>'
                  for c in _cards)
st.markdown('<div style="font-size:.75rem;color:#8b97a8;margin:6px 0 2px">◀ 横にスワイプで切り替え(展開予想 / 差し / 捲り / 捲り差し) ▶</div>'
            '<div style="display:flex;align-items:flex-start;overflow-x:auto;scroll-snap-type:x mandatory;-webkit-overflow-scrolling:touch;gap:12px;scrollbar-width:thin">'
            + _slides + '</div>', unsafe_allow_html=True)
with st.expander("決まり手の率(6艇。この枠のコースで走ったときの、過去の成績)"):
    st.markdown(kim_rates_card(_reg, _nm), unsafe_allow_html=True)
fold_note("2×2のマスの数字は、全国の過去のレース(約13万R)で、同じ組み合わせだったときの実績です。モデルの確率にも、この傾向はほぼ織り込まれています(検証済み)。レースを読む目安として使ってください。", label="2×2のマスとは")

st.markdown("**買い目の確率を見る(直接入力・フォーメーション・ボックス)**")
st.caption("買い目は最大3セットまで。セットごとに、入力のしかたを選べます。確率はモデルの推定値です。")
ta = TA[TA.rid == r.rid].set_index("combo")


def parse_direct(txt):
    seen, bad = [], []
    for tok in re.split(r"[,\s、，]+", txt.strip()):
        if not tok:
            continue
        ds = re.findall(r"[1-6１-６]", tok)
        ds = [str("123456".index(unicodedata.normalize("NFKC", x)) + 1) for x in ds]
        if len(ds) != 3 or len(set(ds)) != 3 or len(re.sub(r"[1-6１-６\-－ー・/]", "", tok)) > 0:
            bad.append(tok)
        elif "-".join(ds) not in seen:
            seen.append("-".join(ds))
    return seen, bad


def boat_pick(label, key):
    """艇のボタンをタップして選ぶ(複数選択。もう一度タップすると外れる)"""
    st.markdown(f'<div style="font-weight:700;margin:6px 0 2px">{label}</div>', unsafe_allow_html=True)
    got = st.pills(label, [1, 2, 3, 4, 5, 6], selection_mode="multi", key=key, format_func=lambda x: f"{EMOJI[x - 1]} {x}", label_visibility="collapsed")
    return got or []


def set_ui(i):
    """1セット分の買い目を選ぶ。戻り値: (出目のリスト, 読み取れなかった入力)"""
    mode = st.radio("買い方", ["フォーメーション", "ボックス", "直接入力"], horizontal=True, key=f"bm_{race}_{i}")
    if mode == "直接入力":
        txt = st.text_area("出目(例: 1-2-3, 1-3-2, 2-1-3 のように、カンマ・スペース・改行で区切って、いくつでも)", key=f"bd_{race}_{i}", height=80,
                           placeholder="1-2-3, 1-3-2\n2-1-3")
        return parse_direct(txt) if txt.strip() else ([], [])
    if mode == "ボックス":
        bs = boat_pick("ボックスにする艇(3艇以上をタップ)", f"bb_{race}_{i}")
        if len(bs) < 3:
            return [], []
        return ["-".join(map(str, p)) for p in itertools.permutations(sorted(bs), 3)], []
    f1 = boat_pick("1着", f"bf1_{race}_{i}")
    f2 = boat_pick("2着", f"bf2_{race}_{i}")
    f3 = boat_pick("3着", f"bf3_{race}_{i}")
    out = ["-".join(map(str, p)) for p in itertools.product(sorted(f1), sorted(f2), sorted(f3)) if len(set(p)) == 3]
    return out, []


def show_set(i, combos, bad):
    if bad:
        st.warning("読み取れなかった入力: " + "、".join(bad) + "　(例: 1-2-3)")
    if not combos:
        st.info("買い目を選ぶと、ここに確率が出ます。")
        return
    ok = [c for c in combos if c in ta.index]
    df = pd.DataFrame({"combo": ok, "prob": [float(ta.loc[c, "prob"]) for c in ok], "rank": [int(ta.loc[c, "rank"]) for c in ok]}).sort_values("prob", ascending=False)
    tot = df.prob.sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("点数", f"{len(df)}点")
    m2.metric("どれかが当たる確率", f"{tot:.2f}%")
    m3.metric("1点あたりの平均確率", f"{tot / len(df):.2f}%")
    has_odds = bool(ODDS)
    show_up = "up" in ta.columns and r.venue == "05"
    heads = ([("出目", True), ("確率(%)", False), ("順位", False)] + ([("展示", False)] if show_up else []) + [("損益分岐(倍)", False)]
             + ([("オッズ", False), ("期待値", False)] if has_odds else []))

    def mk_rows(d):
        out = []
        for _, x in d.iterrows():
            row = ([(combo_html(x.combo), "l", ""), (f"{x.prob:.2f}", "", shade(x.prob, 10)), (f"{int(x['rank'])}位 / 120", "", "")]
                   + ([up_cell(ta.loc[x.combo, "up"], x.prob)] if show_up else [])
                   + [(f"{100 / x.prob:.0f}倍" if x.prob > 0 else "—", "", "")])
            if has_odds:
                o = ODDS.get(x.combo)
                if o is None:
                    row += [("—", "", ""), ("—", "", "")]
                else:
                    ev = x.prob / 100 * o
                    mark = "background:rgba(46,160,67,.28);font-weight:700" if ev >= EV_MIN else ""
                    row += [(f"{o:g}", "", ""), (f"{ev:.2f}", "", mark)]
            out.append(row)
        return out

    if has_odds:
        d2 = df[df.combo.isin(ODDS)].copy()
        d2["ev"] = d2.prob / 100 * d2.combo.map(ODDS)
        good = d2[d2.ev >= EV_MIN].sort_values("ev", ascending=False)
        e1, e2, e3 = st.columns(3)
        e1.metric("オッズ入力済み", f"{len(d2)} / {len(df)}点")
        e2.metric(f"期待値{EV_MIN:g}以上の点", f"{len(good)}点")
        e3.metric("入力済み分の平均期待値", f"{d2.ev.mean():.2f}" if len(d2) else "—")
        if len(good):
            st.success("買う価値あり(期待値の高い順): " + "、".join(f"{c}(×{e:.2f})" for c, e in zip(good.combo, good.ev)))
        elif len(d2):
            st.info(f"この買い目に、期待値{EV_MIN:g}以上の出目はありません。見送りも選択肢です。")
    show = df if len(df) <= 30 else df.head(30)
    st.markdown(html_table(heads, mk_rows(show)), unsafe_allow_html=True)
    if len(df) > 30:
        st.caption(f"確率の高い順に、上位30点を表示しています(全{len(df)}点)。")
        with st.expander(f"残りの{len(df) - 30}点も見る"):
            st.markdown(html_table(heads, mk_rows(df.iloc[30:])), unsafe_allow_html=True)


def parse_odds(txt):
    """『1-2-3 25.4』のような行を {出目: オッズ} に。全角・区切り違いも読む"""
    t = unicodedata.normalize("NFKC", txt)
    out = {}
    for a, b, c, o in re.findall(r"([1-6])\s*[-ー=・/]\s*([1-6])\s*[-ー=・/]\s*([1-6])[\s:,=×x]+(\d+(?:\.\d+)?)", t):
        if len({a, b, c}) == 3 and float(o) > 0:
            out[f"{a}-{b}-{c}"] = float(o)
    return out


@st.cache_data(ttl=60, show_spinner=False)
def fetch_odds(d8, jcd, rno):
    """公式サイトの3連単オッズ(120点)を1回で取る。列=1着の艇、行=2着×3着。60秒は同じ結果を使い回す"""
    import requests
    h = requests.get("https://www.boatrace.jp/owpc/pc/race/odds3t", params={"rno": rno, "jcd": jcd, "hd": d8},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=25).text
    m = re.search(r'<tbody class="is-p3-0">(.*?)</tbody>', h, re.S)
    out = {}
    if not m:
        return out
    left, second = [0] * 6, [0] * 6
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S):
        cells = re.findall(r"<td([^>]*)>(.*?)</td>", tr, re.S)
        k = 0
        for g in range(6):
            if left[g] == 0:
                if k >= len(cells):
                    break
                a, v = cells[k]
                k += 1
                rs = re.search(r'rowspan="(\d+)"', a)
                left[g] = int(rs.group(1)) if rs else 1
                second[g] = int(re.sub(r"\D", "", v) or 0)
            if k + 1 >= len(cells):
                break
            b = int(re.sub(r"\D", "", cells[k][1]) or 0)
            vo = cells[k + 1][1]
            k += 2
            left[g] -= 1
            try:
                o = float(vo.strip().replace(",", ""))
            except ValueError:
                continue
            if len({g + 1, second[g], b}) == 3:
                out[f"{g + 1}-{second[g]}-{b}"] = o
    return out


st.markdown("**オッズと期待値(期待値＝確率×オッズ。1を超えれば、確率上は買う価値あり)**")
fk = f"fo_{date_iso}_{venue}_{race}"
ob1, ob2 = st.columns([1, 2])
if ob1.button("最新オッズを取得", key=f"fb_{race}", help="公式サイトから、このレースの3連単オッズ全120点を取ります(10秒ほど)"):
    with st.spinner("公式サイトからオッズを取得中…"):
        try:
            st.session_state[fk] = (fetch_odds(date_iso.replace("-", ""), venue, race), dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S"))
        except Exception as e:
            st.session_state[fk] = ({}, None)
            ob2.error("取得できませんでした。しばらくして、もう一度お試しください。")
got, got_at = st.session_state.get(fk, ({}, None))
if got_at:
    if got:
        ob2.caption(f"{got_at}時点のオッズ({len(got)}点)。更新するときは、もう一度ボタンを押します。")
    else:
        ob2.warning("オッズがありません(発売前、または、レース終了後です)。下の欄に、手入力もできます。")
with st.expander("オッズを手入力する(取得できないとき・一部だけ試したいとき)"):
    st.caption("1行に1点、「出目 オッズ」の形で入力します(例: 1-2-3 12.5)。取得したオッズより、手入力が優先されます。")
    odds_txt = st.text_area("オッズ", key=f"od_{race}", height=110, placeholder="1-2-3 12.5\n1-3-2 18.0\n2-1-3 30.2", label_visibility="collapsed")
EV_MIN = st.number_input("期待値の基準(モデルの誤差を見込んで、1.1〜1.2くらいが目安)", min_value=0.5, max_value=3.0, value=1.1, step=0.05, key="evmin")
ODDS = {**got, **parse_odds(odds_txt)}

tabs = st.tabs(["買い目1", "買い目2", "買い目3"])
sets = []
for i, tb in enumerate(tabs, 1):
    with tb:
        cm, bd = set_ui(i)
        sets.append(cm)
        show_set(i, cm, bd)
used = [(i + 1, [c for c in cm if c in ta.index]) for i, cm in enumerate(sets) if cm]
if len(used) >= 2:
    allc = sorted({c for _, cm in used for c in cm})
    rows_s = [[(f"買い目{i}", "l", ""), (f"{len(cm)}点", "", ""), (f"{sum(float(ta.loc[c, 'prob']) for c in cm):.2f}", "", "")] for i, cm in used]
    rows_s.append([("<b>全セットの合計(重複は1点と数える)</b>", "l", ""), (f"<b>{len(allc)}点</b>", "", ""), (f"<b>{sum(float(ta.loc[c, 'prob']) for c in allc):.2f}</b>", "", "")])
    st.markdown("**セットごとの点数と、どれかが当たる確率(%)**")
    st.markdown(html_table([("買い目", True), ("点数", False), ("当たる確率(%)", False)], rows_s), unsafe_allow_html=True)
if sets and any(sets):
    fold_note("「損益分岐」は、その出目のオッズが、この倍率より高ければ、確率から見て期待値がプラスになる目安です(モデルの確率が正しい場合)。",
         "「どれかが当たる確率」は、選んだ出目のどれか1つが的中する確率の合計です。", label="損益分岐・当たる確率とは")

_px = st.expander("各艇が1着のときの、2着の確率(%)(展開予想に出ない穴の艇も、ここで見られます)", key=f"piex_{race}", on_change="rerun")
if getattr(_px, "open", True):
    with _px:
        a = st.radio("1着の艇", [1, 2, 3, 4, 5, 6], horizontal=True, format_func=lambda x: f"{EMOJI[x - 1]} {x}号艇", key="pie1", label_visibility="collapsed")
        s2 = S2[(S2.rid == r.rid) & (S2["first"] == a)]
        p1v = s2.p_first.iloc[0] if len(s2) else 0
        pc1, pc2 = st.columns([1, 2])
        pc1.metric(f"{a}号艇が1着になる確率", f"{p1v}%")
        pc2.altair_chart(pie(s2, "second", "2着"), width="stretch")

st.caption("数字はモデルの推定値です。検証でも、確率の高い出目を買った回収率は100%に届いていません。")

