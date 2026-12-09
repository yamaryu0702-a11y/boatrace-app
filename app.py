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
  .stButton > button { background: rgba(34,211,238,.10); border: 1px solid #22d3ee; color: #67e8f9; border-radius: 999px; }
  .stButton > button:hover { background: rgba(34,211,238,.22); border-color: #67e8f9; color: #fff; }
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
    got = P.get_before(venue, ymd, races)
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
    return ('<div class="card"><h4>決まり手の率(各艇が、この枠のコースで走ったとき・全国)</h4>'
            '<div style="font-size:.75rem;color:#8b97a8;margin-bottom:4px">1号艇は負け方(1コースで差された・捲られた・捲り差された率)、'
            '2〜6号艇は勝ち方(そのコースで差し・捲り・捲り差しで1着になった率)。(平均)は、そのコースの全選手の平均。'
            '平均の1.3倍以上は濃い黄色、1.1倍以上は薄い黄色、0.8倍以下は灰色。走数が少ない選手は平均に寄せています。</div>'
            + html_table(heads, rows) + '</div>')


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

venue = st.radio("場", venues, index=venues.index(qp.get("v")) if qp.get("v") in venues else 0, format_func=lambda v: NAMES[v], horizontal=True) if len(venues) > 1 else venues[0]
if len(venues) == 1:
    st.subheader(NAMES[venue])
races = sorted({k[1] for k in bent if k[0] == venue})

# ---- 選手の個別ページ(選手名のリンクから) ----
if qp.get("p"):
    _rr, _pb = qp.get("race", ""), qp.get("b", "")
    if _rr.isdigit():
        st.markdown(f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={_rr}" target="_self">← {NAMES[venue]} {_rr}R に戻る</a>', unsafe_allow_html=True)
    else:
        st.markdown(f'<a class="rl" href="?d={date_iso}&amp;v={venue}" target="_self">← レース一覧に戻る</a>', unsafe_allow_html=True)
    _motor = None
    if _rr.isdigit() and _pb.isdigit():
        _motor = (venue, (bent.get((venue, int(_rr), int(_pb))) or {}).get("motor_no"), date_iso)
        # 同じレースの選手へ切り替え(◀ 前の艇 / 1〜6号艇 / 次の艇 ▶)
        _crew = [(b, bent[(venue, int(_rr), b)]) for b in range(1, 7) if (venue, int(_rr), b) in bent and bent[(venue, int(_rr), b)].get("regno")]
        if len(_crew) >= 2:
            _href = lambda b, d: f'?d={date_iso}&amp;v={venue}&amp;race={_rr}&amp;p={d["regno"]}&amp;b={b}'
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

# ---- 表紙(レース一覧) ----
if ss.get("race") is None:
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
    heads = [("R", True), ("締切", False), ("型(本命の1着%)", False), ("1号艇の1着(%)", False), ("逃げ(%)", False), ("差し(%)", False), ("まくり(%)", False),
             ("まくり差し(%)", False), ("万舟(%)", False), ("逃げやすいスリット(%)", False), ("潮", True), ("潮の判定", True), ("目印", False), ("本命の3連単", False), ("確率(%)", False)]
    rows = []
    for _, x in R.iterrows():
        mando_hot = pd.notna(x.mando) and x.mando >= 25
        rows.append([(f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={int(x.race)}" target="_self">{int(x.race)}R</a>', "l race", ""), (x.deadline or "—", "", ""),
                     (f"{kata(MXW[x.race])[0]} ({MXW[x.race]:.0f})", "", kata(MXW[x.race])[1]), (num(x.p1), "", shade(x.p1, 100)),
                     (num(x.p_nige), "", ""), (num(x.p_sashi), "", ""), (num(x.p_makuri), "", ""), (num(x.p_mz), "", ""),
                     (num(x.mando), "hot" if mando_hot else "", ""), (num(x.get("p_slit")), "", ""), (x.tide or "—", "l", ""), (x.tide_judge or "—", "l", ""),
                     (str(int(x.n_tags)), "good" if x.n_tags > 0 else "", ""), (combo_html(x.top_combo), "", ""), (num(x.top_prob, "{:.1f}"), "", "")])
    st.markdown(html_table(heads, rows), unsafe_allow_html=True)
    st.caption("レース名(1R, 2R …)を押すと、そのレースの詳細ページに移ります。")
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
if r.tide:
    st.caption(f"潮: {r.tide}　→　{r.tide_judge}")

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
    return f'<a class="rl" href="?d={date_iso}&amp;v={venue}&amp;race={race}&amp;p={reg}&amp;b={int(x.boat)}" target="_self">{x["name"]}</a>'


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


heads = [("艇", True), ("選手", True), ("級", True), ("調子", True), ("全国順位", False), ("この枠(コース別)", False), ("1着率(%)", False), ("2連対率(%)", False), ("3連対率(%)", False), ("平均ST", False), ("展示タイム", False), ("モーター2連率(%)", False), ("モーター順位", False)]
rows = [[(chip(x.boat), "l", ""), (name_link(x), "l", ""), (str(x["class"]), "l", ""), form_cell(x.get("f10")), *rating_cell(x), (num(x.win, "{:.1f}"), "", shade(x.win, 80)),
         (num(_p2.get(int(x.boat)), "{:.1f}"), "", shade(_p2.get(int(x.boat)), 100)),
         (num(x.top3, "{:.1f}"), "", shade(x.top3, 100)), (num(x.get("f20_st"), "{:.3f}"), "", ""), (num(x.exhibit, "{:.2f}"), "", ""), (num(x.motor_2r, "{:.1f}"), "", ""), motor_rank_cell(x)]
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


# 判定ごとの、その枠の1着率・3連対率の上下(pt。その枠の全体との差)。多摩川 2023-11〜2026-12、枠ごとに約6,800走
# 並びは [大バフ, バフ, 普通, デバフ, 大デバフ] の (1着, 3連対)
LAP_EFF = {1: [(10.4, 8.5), (6.9, 5.3), (0.1, 0.5), (-7.2, -5.9), (-9.8, -9.3)],
           2: [(12.0, 16.8), (2.2, 6.7), (-0.3, -0.3), (-3.5, -7.5), (-6.6, -13.2)],
           3: [(10.9, 17.8), (3.1, 7.9), (-1.1, -1.1), (-3.2, -7.1), (-3.8, -12.7)],
           4: [(7.7, 13.0), (3.1, 8.3), (-0.3, -0.9), (-4.2, -6.7), (-4.0, -12.5)],
           5: [(5.7, 17.5), (2.0, 11.4), (-0.6, -2.1), (-2.7, -9.4), (-2.2, -14.4)],
           6: [(3.9, 18.8), (1.2, 8.3), (-0.8, -2.2), (-0.7, -7.4), (-1.8, -13.1)]}
LV = [("大バフ", "background:rgba(63,185,80,.38);color:#d7ffe0;font-weight:700"), ("バフ", "background:rgba(63,185,80,.16);color:#3fb950;font-weight:700"),
      ("普通", "color:#8b97a8"), ("デバフ", "background:rgba(240,180,41,.16);color:#f0b429;font-weight:700"),
      ("大デバフ", "background:rgba(248,81,73,.32);color:#ffd9d6;font-weight:700")]
SUB = '<br><span style="font-size:.7rem;font-weight:400;opacity:.85">'


def lap_buff_cell(raw, b):
    """一周の平均との差から、枠のいつもの差を引いて、バフ/デバフを判定する。±0.2秒以内は誤差(普通)。過去の同じ判定の成績の上下も出す"""
    v = raw - LAP_OFF[b]
    k = 0 if v <= -0.45 else (1 if v <= -0.2 else (4 if v >= 0.45 else (3 if v >= 0.2 else 2)))
    lab, stl = LV[k]
    w, t3 = LAP_EFF[b][k]
    eff = "" if k == 2 else f"{SUB}過去: 1着 {w:+.1f} / 3連対 {t3:+.1f}pt</span>"
    return (f'{lab} {v:+.2f}{eff}{SUB}平均との差 {raw:+.2f}</span>', "", stl)


_ex, _lap, _turn, _str = _ori_col("exhibit"), _ori_col("lap"), _ori_col("turn"), _ori_col("straight")
_ORI_ADJ = venue == "05"
st.markdown("**オリジナル展示(展示航走のタイム)**")
if not _lap:
    st.caption("まだ取り込まれていません。上の「このレースの展示タイムを取り込む」で、展示タイムと一緒に取り込みます(公式サイトに出たあと)。")
else:
    _lm = float(np.mean(list(_lap.values())))
    oh = [("艇", True), ("選手", True), ("展示タイム", False), ("一周", False), ("一周 枠補正の差", False), ("まわり足", False), ("直線", False)] \
        + ([("一周+直線 いつもとの差", False)] if _ORI_ADJ else [])
    orows = []
    for _, x in bb.iterrows():
        b = int(x.boat)
        lap_d = lap_buff_cell(_lap[b] - _lm, b) if b in _lap else ("—", "", "")
        row = [(chip(b), "l", ""), (str(x["name"]), "l", ""),
               (num(_ex.get(b), "{:.2f}"), "", _rank_style(_ex, b)), (num(_lap.get(b), "{:.2f}"), "", RAW), lap_d,
               (num(_turn.get(b), "{:.2f}"), "", RAW), (num(_str.get(b), "{:.2f}"), "", RAW)]
        if _ORI_ADJ:
            ol, os_ = x.get("ori_lap"), x.get("ori_str")
            if ol is None or pd.isna(ol):
                row.append(("—", "", ""))
            else:
                v = ol + os_
                lab, stl = LV[0 if v <= -0.5 else (1 if v <= -0.25 else (4 if v >= 0.5 else (3 if v >= 0.25 else 2)))]
                dw, dt = float(x.win) - float(x.get("win0", x.win)), float(x.top3) - float(x.get("top30", x.top3))
                row.append((f'{lab} {v:+.2f}{SUB}予想への反映: 1着 {dw:+.1f} / 3連対 {dt:+.1f}pt</span>'
                            f'{SUB}一周 {ol:+.2f} / 直線 {os_:+.2f}</span>', "", stl))
        orows.append(row)
    st.markdown(html_table(oh, orows), unsafe_allow_html=True)
    fold_note("単位は秒(小さいほど速い)。展示タイムは、一番速い艇を緑、一番遅い艇を黄色。"
               "一周・まわり足・直線の生のタイムは、1号艇が内側を回るぶん速く出るなど枠で差があるので、色分けしていません(灰色)。判断には「枠補正の差」を見てください。",
               "一周 枠補正の差: 一周の「レース平均との差」(小さい字)から、その枠のいつもの差(1号艇 -0.35、2号艇 -0.07、3号艇 +0.06、4号艇 +0.10、5・6号艇 +0.13)を引いた値。"
               "±0.2秒以内は誤差の範囲で「普通」。-0.2秒以下は「バフ」(-0.45以下は「大バフ」)、+0.2秒以上は「デバフ」(+0.45以上は「大デバフ」)。"
               "「過去」は、多摩川の過去3年で、同じ枠・同じ判定だった艇の1着率・3連対率が、その枠の全体よりどれだけ上下したか(ポイント)。"
               "外枠ほど、1着率より3連対率に大きく出ます。"
               "※平和島の基準は多摩川の値を仮に使っています。",
               ("一周+直線 いつもとの差: 一周・直線それぞれを、平均との差から「この枠のいつもの差」と「本人の直近30走のいつもの差」を引いた値の合計。"
                  "±0.25秒以内は「普通」。-0.25秒以下は「バフ」(-0.5以下は「大バフ」)、+0.25秒以上は「デバフ」(+0.5以上は「大デバフ」)。"
                  "過去3年の割合は、普通 約6割、バフ・デバフ 各約15%、大バフ・大デバフ 各約5%。この値で1着・2着・3着の確率を補正しています(過去3年の検証で改善)。"
                  "「予想への反映」は、この補正で、上の出走表の1着率・3連対率が何ポイント動いたか(補正なしとの差)。他の艇が速い・遅いことでも動きます。"
                  "まわり足は、検証で着順との関係がほとんど無かったので、補正には使っていません。"
                  if _ORI_ADJ else "平和島は、データがたまるまで、予想の補正には使わず表示だけです。"), label="オリジナル展示の見方")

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
    tags = [x for x in str(r.tags).split(" / ") if x]
    tag_html = "".join(f'<span class="tag{" warn" if x.startswith("万舟") else ""}">{x}</span>' for x in tags) or "当てはまる目印はありません"
    st.markdown(f'<div class="card"><h4>決まり手の確率(%)</h4>{kim_bar(r)}<p style="font-size:.8rem;margin:0 0 8px">型 <b style="{kata(B[B.race == r.race].win.max())[1]}">{kata(B[B.race == r.race].win.max())[0]}</b>(本命の1着 {B[B.race == r.race].win.max():.0f}%)　1号艇の1着 <b>{r.p1}%</b>　万舟 <b>{"—" if pd.isna(r.mando) else int(r.mando)}%</b><br>逃げやすいスリットになる確率(平均STからの予想・1着率には不使用) <b>{num(r.get("p_slit"))}%</b></p>'
                f'<h4>目印</h4><div style="font-size:.78rem;color:#8b97a8;margin-bottom:4px">検証で回収率が比較的高かった条件。買いの推奨ではありません</div>{tag_html}</div>', unsafe_allow_html=True)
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
st.markdown(kim_rates_card(_reg, _nm), unsafe_allow_html=True)
# 展開予想と4分類のカード(差し・捲り・捲り差し)は、横にスワイプして切り替える(スクロールスナップ)
_cards = [tenkai_card(_t, _reg, _nm)] + [pair_card(_cfg, _reg, _nm, _t, _pw) for _cfg in PAIRS]
_slides = "".join(f'<div style="flex:0 0 100%;scroll-snap-align:start;box-sizing:border-box;padding-right:2px">{c}</div>'
                  for c in _cards)
st.markdown('<div style="font-size:.75rem;color:#8b97a8;margin:6px 0 2px">◀ 横にスワイプで切り替え(展開予想 / 差し / 捲り / 捲り差し) ▶</div>'
            '<div style="display:flex;align-items:flex-start;overflow-x:auto;scroll-snap-type:x mandatory;-webkit-overflow-scrolling:touch;gap:12px;scrollbar-width:thin">'
            + _slides + '</div>', unsafe_allow_html=True)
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

st.markdown("**各艇が1着のときの、2着の確率(%)**")
a = st.radio("1着の艇", [1, 2, 3, 4, 5, 6], horizontal=True, format_func=lambda x: f"{EMOJI[x - 1]} {x}号艇", key="pie1", label_visibility="collapsed")
s2 = S2[(S2.rid == r.rid) & (S2["first"] == a)]
p1v = s2.p_first.iloc[0] if len(s2) else 0
pc1, pc2 = st.columns([1, 2])
pc1.metric(f"{a}号艇が1着になる確率", f"{p1v}%")
pc2.altair_chart(pie(s2, "second", "2着"), width="stretch")

st.caption("数字はモデルの推定値です。検証でも、確率の高い出目を買った回収率は100%に届いていません。")

