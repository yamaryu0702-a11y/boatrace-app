"""当日予想スクリプト(平和島・多摩川)。

使い方:
  python predict.py                         # 今日の平和島・多摩川の全レース
  python predict.py 2026-11-20 --venues 04  # 日付と場を指定(04=平和島, 05=多摩川)
  python predict.py --race 12               # 12Rだけ
  python predict.py --no-before             # 直前情報(展示タイム)を取らない(展示前の予想)
  python predict.py --update                # 先に最新の成績を取り込み、履歴・特徴量を更新する
  python predict.py 2026-11-14 --check      # 過去日で、当日用の特徴量が学習時と一致するか検証

出力: レースごとの 決まり手の確率 / イン逃げ確率 / 艇ごとの1着率・3連対率 / 3連単の上位、
      data/predict_YYYYMMDD.csv, data/predict_YYYYMMDD_trifecta.csv
"""
import argparse
import datetime as dt
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import beforeinfo as bi
import features as ft
import fetch as fetchmod
import tide736 as t7
from parse import parse_b
from trifecta_lib import COMBO, PERMS, tri_probs

NAMES = {"04": "平和島", "05": "多摩川"}
RF = ["nat_win_d", "exh_d", "f20_st_d", "c_win_all_d", "cls_d", "motor_2r_d", "mo60_d", "rt_d"]
KIM_NAMES = ft.KIM_NAMES


# ------------------------------------------------------------ データ更新
def update_data(target):
    """最新の成績(K)・番組表(B)を取り込み、履歴と特徴量を作り直す"""
    last = max(p.stem[1:] for p in Path("data/raw").glob("K*.TXT"))
    last = dt.date(2000 + int(last[:2]), int(last[2:4]), int(last[4:6]))
    day = last + dt.timedelta(days=1)
    got = 0
    while day < target:
        ok = [fetchmod.fetch_one(k, day) for k in ("B", "K")]
        print(f"  取得 {day} B={'○' if ok[0] else '-'} K={'○' if ok[1] else '-'}")
        got += all(ok)
        day += dt.timedelta(days=1)
    if got:
        for s in ("parse.py", "build_form.py", "build_course.py", "build_kimarite.py"):
            print("  実行", s, flush=True)
            subprocess.run([sys.executable, "-W", "ignore", s], check=True, capture_output=True)
    else:
        print("  新しい成績はありません(更新なし)")


# ------------------------------------------------------------ 当日の特徴量
def history_form(H, regnos, boats):
    """学習時(build_form/build_course)と同じ定義で、選手の直近成績とコース別勝率を作る"""
    # コース別の全国平均(平滑化の事前分布)は、全選手の履歴から計算する
    allc = pd.to_numeric(H.course, errors="coerce")
    allw = (pd.to_numeric(H.finish, errors="coerce") == 1).astype(int)
    prior_all = allw[allc.between(1, 6) & H.finish.notna()].groupby(allc[allc.between(1, 6) & H.finish.notna()]).mean()
    H = H[H.regno.isin(regnos) & H.finish.notna()].copy()
    H["race"] = H.race.astype(int)
    H = H.sort_values(["regno", "date", "race"])
    fin = pd.to_numeric(H.finish, errors="coerce")
    H["fin_n"] = fin.fillna(6).clip(upper=6)
    H["win"] = (fin == 1).astype(int)
    st = pd.to_numeric(H.start_time, errors="coerce")
    st[(st < -0.2) | (st > 0.5)] = np.nan
    H["st"] = st
    H["cn"] = pd.to_numeric(H.course, errors="coerce")
    prior = prior_all
    out = {}
    for reg, b in zip(regnos, boats):
        h = H[H.regno == reg]
        last10, last20 = h.fin_n.tail(10), h.st.tail(20)
        hc = h[h.cn == b]
        out[(reg, b)] = {
            "f10_avg": last10.mean() if len(last10) >= 5 else np.nan,
            "f20_st": last20.mean() if last20.notna().sum() >= 5 else np.nan,
            "c_win_all": (hc.win.sum() + 15 * prior.get(float(b), 0.0)) / (len(hc) + 15),
        }
    return out


# ------------------------------------------------------------ スリットの予想(1着率には影響させない。表示専用)
# 12分類のうち、逃げやすい形(1,2,3,4,5,7,その他)になる確率を、平均ST(枠なり)から予想するロジスティック回帰(全期間で学習。検証: AUC0.60)
SLIT_MU = [0.158216, 0.160798, 0.161075, 0.161654, 0.162927, 0.162959, 0.024097, 0.002647, 0.002484, -0.012315, -0.000503, 0.00014, -0.027461, -0.00014, -0.003666, -0.002507, -0.002484]
SLIT_SD = [0.025482, 0.025761, 0.025812, 0.026246, 0.027057, 0.028035, 0.028106, 0.020839, 0.019949, 0.031874, 0.021046, 0.021156, 0.02828, 0.021156, 0.026196, 0.02172, 0.019949]
SLIT_COEF = [-0.016851, -0.094764, -0.000705, 0.043094, -0.001327, -0.032704, -0.065654, 0.070796, 0.051249, 0.073772, -0.055448, 0.071482, 0.030269, -0.071482, 0.001025, 0.0017, -0.051249]
SLIT_B = 0.573949


def _slit_stats(F):
    s = list(F)
    m = lambda *ix: float(np.mean([s[i - 1] for i in ix]))
    return [m(3, 4, 5, 6) - m(1, 2), m(4, 5, 6) - m(1, 2, 3), s[1] - max(s[0], s[2]), m(2, 3) - m(1, 4, 5, 6), m(3, 4) - m(1, 2, 5, 6),
            min(s[0], s[1], s[3], s[4], s[5]) - s[2], m(1, 2, 5, 6) - m(3, 4), s[0] - m(2, 3, 4, 5, 6), m(1, 2, 3, 4) - m(5, 6), m(1, 2, 3) - m(4, 5, 6)]


def slit_easy_prob(st6):
    """6艇(枠順)の平均STから、逃げやすいスリットの形になる確率(0〜1)。平均STが4艇未満しか無いときはNone"""
    a = np.array(st6, dtype=float)
    if np.isnan(a).sum() > 2:
        return None
    a[np.isnan(a)] = np.nanmean(a)
    x = np.array(list(a) + [a[0] - a[1:].min()] + _slit_stats(a))
    z = float(((x - np.array(SLIT_MU)) / np.array(SLIT_SD)) @ np.array(SLIT_COEF) + SLIT_B)
    return 1 / (1 + np.exp(-z))


def motor_scores(E, L, date, venue):
    """モーターの直近成績(他の選手が使った直近60走の、実力から見た期待との差)"""
    if (L.motor_2r.fillna(0) == 0).all():
        print(f"  ※{NAMES[venue]}: 全モーターの2連率が0(入れ替え直後)。モーター成績は中立にします")
        return np.zeros(len(L)), np.zeros(len(L))
    period = int(np.searchsorted(ft.REPLACE.get(venue, []), date, side="right"))
    past = E[(E.date < date) & E.mkey.notna()]
    groups = {k: g for k, g in past.groupby("mkey")}
    mo, mx = [], []
    for _, r in L.iterrows():
        g = groups.get(f"{venue}_{period}_{int(r.motor_no)}") if pd.notna(r.motor_no) else None
        if g is None:
            mo.append(0.0); mx.append(0.0)
            continue
        g = g[g.regno != r.regno].tail(60)
        mo.append(g.r_top3.sum() / (len(g) + 20))
        mx.append(g.r_win.sum() / (len(g) + 20))
    return np.array(mo), np.array(mx)


def tide_info(date, deadline):
    d = dt.date.fromisoformat(date)
    try:
        t7.level(d, deadline, "haneda")
    except Exception:
        ym = d.strftime("%Y-%m")
        subprocess.run([sys.executable, "fetch_tide736.py", ym, ym], capture_output=True)
        t7.load.cache_clear()
    try:
        lv, nm = t7.level(d, deadline, "haneda"), t7.tide_name(d, "haneda")
        tr = t7.trend(d, deadline, "haneda")
        easy, hard = ft.tide_flags(date, deadline)
        return nm, lv, tr, easy, hard
    except Exception:
        return None, np.nan, 0.0, 0, 0


WEATHER = {}   # (場, R) -> 展示のころの天候(風速・風向コード・波高、日付 ymd)。風の目印に使う
DIR8 = ["北", "北東", "東", "南東", "南", "南西", "西", "北西"]
NORTH_CODE = {"04": 13, "05": 1}   # 公式サイトの風向コード(1〜16、時計回りに22.5度ずつ)は、コースの図の向きに合わせて場ごとに回っている。その場で「北の風」を表すコード
# 場ごとの風の目印: (向き, 何m以上, 呼び名, 言葉, 目印を付ける艇, [(名前, 展示前の評価%, 実際の1着%)], レース数)。
# 2021-03〜2026-12 の成績から、展示のころに分かる風(1つ前のレースの風)で数えた。発走時の風で数えると、差はもう少し大きい
WIND_MARK = {"04": [(("北", "北東"), 3, "北寄りの風", "5・6号艇に注意", (5, 6), [("5号艇", 7.9, 9.2), ("6号艇", 4.4, 5.9), ("1号艇", 44.4, 41.9)], 1807)],
             "05": [(("南東", "南"), 3, "南寄りの風", "1号艇に有利", (1,), [("1号艇", 54.0, 57.1), ("評価55%以上の1号艇", 68.3, 71.1)], 1752),
                    (("北西", "北", "北東", "東"), 4, "北〜東の風", "1号艇に注意", (1,), [("1号艇", 53.8, 51.2), ("評価55%以上の1号艇", 68.5, 65.4)], 974)]}


def wind_now(venue, race, date=None):
    """展示のころの風 (風速m, 8方位の名前)。まだ取れていない・別の日・無風なら None"""
    w = WEATHER.get((venue, int(race)))
    if not w or (date and w.get("ymd") != date.replace("-", "")):
        return None
    try:
        ws, code = float(w["wind_speed"]), int(w["wind_dir_code"])
    except (KeyError, TypeError, ValueError):
        return None
    if ws <= 0 or not 1 <= code <= 16 or venue not in NORTH_CODE:
        return None
    return ws, DIR8[((code - NORTH_CODE[venue]) % 16 + 1) // 2 % 8]


def wind_mark(venue, race, date=None):
    """当てはまる風の目印(WIND_MARK の1行)。なければ None"""
    w = wind_now(venue, race, date)
    return next((m for m in WIND_MARK.get(venue, []) if w and w[1] in m[0] and w[0] >= m[1]), None)


_BG = ThreadPoolExecutor(max_workers=3)   # 風だけを、公式サイトから裏で取る


def _fetch_weather(venue, ymd, r):
    try:
        w = bi.parse(bi.fetch_html(venue, ymd, r))[1]
        if w:
            WEATHER[(venue, int(r))] = {**w, "ymd": ymd}
    except Exception:
        pass


def _from_venue_page(venue, ymd, r, reg, wait):
    """場のサイトの1ページから、展示タイムとオリジナル展示を一度に取る(約0.1秒。公式サイトは1ページ8〜10秒かかる)。
    番組表 reg {艇: 登番} と6艇とも選手が合うときだけ使う。戻り値: 艇のリスト / [] = まだ展示前 / None = 使えない(公式サイトから取る)"""
    import original
    html = original.fetch_html(venue, int(r), ymd, wait=wait, timeout=8)
    t = original.parse_tenji(venue, html)
    if sorted(t) != [1, 2, 3, 4, 5, 6] or any(t[b]["regno"] != str(reg.get(b)) for b in t):
        return None
    n = sum(t[b]["exhibit_time"] != "" for b in t)
    if n < 6:
        return [] if n == 0 else None
    ori = {o["boat"]: o for o in (original.parse_tamagawa(html) if venue == "05" else original.parse(html))}
    return [{"boat": b, **t[b], **{c: ori[b][c] for c in ORI_SHOW if b in ori}} for b in sorted(t)]


def get_before(venue, ymd, races, regs=None):
    """展示タイムとオリジナル展示。regs {R: {艇: 登番}}(番組表)があれば、先に場のサイトを見る。取れなければ公式サイトから取る"""
    def one(r):
        if regs and regs.get(int(r)):
            try:
                got = _from_venue_page(venue, ymd, r, regs[int(r)], 0 if len(races) == 1 else 1.0)
            except Exception:
                got = None
            if got:
                if WEATHER.get((venue, int(r)), {}).get("ymd") != ymd:
                    _BG.submit(_fetch_weather, venue, ymd, r)
                return r, got
            if got == [] and len(races) > 1:   # まとめて取るときは、展示前のレースで公式サイトを待たない
                return r, []
        try:
            boats, w = bi.parse(bi.fetch_html(venue, ymd, r))
            if w:
                WEATHER[(venue, int(r))] = {**w, "ymd": ymd}
            if boats:   # オリジナル展示(一周・まわり足・直線)も取る。取れなければ展示タイムだけ
                try:
                    import original
                    html = original.fetch_html(venue, int(r), ymd)
                    ori = {o["boat"]: o for o in (original.parse_tamagawa(html) if venue == "05" else original.parse(html))}
                    for b in boats:
                        o = ori.get(int(b["boat"]))
                        # 平和島のページは「今日」の分しか出ないので、登番が合う艇だけ使う(過去の日を開いたときに今日の分を混ぜない)
                        if o and (venue != "04" or str(o.get("regno")) == str(b.get("regno"))):
                            for c in ORI_SHOW:
                                b[c] = o[c]
                except Exception:
                    pass
            return r, boats
        except Exception:
            return r, []
    with ThreadPoolExecutor(max_workers=3) as ex:
        return dict(ex.map(one, races))


_RSTATE = {}


def rating_strength(L):
    """自作レーティング(ratings.py)の、各艇の走る前の強さ。進入は枠番とみなす。状態ファイルが無いときは0"""
    try:
        import ratings
        if "s" not in _RSTATE:
            _RSTATE["s"] = pickle.load(open(ratings.STATE_FILE, "rb"))
        return ratings.live_strength(_RSTATE["s"], L.regno.tolist(), L.venue.iloc[0], L.boat.tolist())
    except Exception:
        return [0.0] * len(L)


# 展示タイムの「いつもの差」。6艇平均との差から、枠のいつもの差を引き、その日より前の直近30走の合計 / (走数+10) をとる(平和島・多摩川での展示)
EX_OFF = {"04": (-0.0207, -0.0009, 0.0069, 0.0008, 0.0061, 0.0078), "05": (-0.0157, -0.0019, 0.0032, 0.0038, 0.0063, 0.0044)}
_EXU = {}


def exhibit_use(E, L, date):
    """L の各艇の展示タイムが、本人のいつもより何秒遅いか(マイナスが早い)。6艇そろわなければ NaN"""
    key = (len(E), E.date.max())
    if _EXU.get("key") != key:
        t = E.exhibit_time.where(E.exhibit_time.between(6.0, 7.5))
        g = t.groupby(E.key)
        v = (t - g.transform("mean")).where(g.transform("count") == 6) - [EX_OFF[a][int(b) - 1] for a, b in zip(E.venue, E.boat)]
        X = pd.DataFrame({"regno": E.regno, "date": E.date, "race": E.race, "v": v}).dropna().sort_values(["regno", "date", "race"])
        _EXU.update(key=key, by={r: (q.date.to_numpy(), q.v.to_numpy()) for r, q in X.groupby("regno")})
    g = L.groupby("race").exhibit_time
    d = (L.exhibit_time - g.transform("mean")).where(g.transform("count") == 6)
    out = []
    for r, v, b, x in zip(L.regno, L.venue, L.boat, d):
        h = _EXU["by"].get(str(r))
        u = h[1][h[0] < date][-30:] if h is not None else np.zeros(0)
        out.append(x - EX_OFF[v][int(b) - 1] - u.sum() / (len(u) + 10))
    return out


_FORM = {}   # build_live で使い回す、展示に関係ない材料


def build_live(date, venue, bent, brace, E, H, mu, sd, before):
    rows = []
    for (v, r, b), d in bent.items():
        if v != venue:
            continue
        rows.append({"date": date, "venue": v, "race": r, "boat": b, "regno": d["regno"], "name": d["name"],
                     "class": d["class"], "weight": float(d["weight"]), "nat_win": d["nat_win"],
                     "loc_win": d["loc_win"], "motor_no": d["motor_no"], "motor_2r": d["motor_2r"],
                     "boat_2r": d["boat_2r"], "deadline": brace.get((v, r), {}).get("deadline", "")})
    L = pd.DataFrame(rows)
    if L.empty:
        return L
    ex = {}
    for r, boats in before.items():
        for b in boats:
            ex[(r, b["boat"])] = b.get("exhibit_time", np.nan)
    L["exhibit_time"] = [ex.get((r, b), np.nan) if ex.get((r, b), "") != "" else np.nan for r, b in zip(L.race, L.boat)]
    L["exhibit_time"] = pd.to_numeric(L.exhibit_time, errors="coerce")
    for c in ORI_SHOW:   # オリジナル展示(取れたときだけ)
        v = {(r, b["boat"]): b.get(c, np.nan) for r, boats in before.items() for b in boats}
        L[c] = pd.to_numeric(pd.Series([v.get((r, b), np.nan) for r, b in zip(L.race, L.boat)], index=L.index).replace("", np.nan), errors="coerce")
    L = ori_features(L)
    # 直近成績とモーター成績は、展示を取り込んでも変わらない。同じ日・同じ場なら、計算済みのものを使う
    key = (date, venue, tuple(L.regno), tuple(L.boat), tuple(L.motor_no), tuple(L.motor_2r), len(H), len(E))
    if key not in _FORM:
        if len(_FORM) >= 6:
            _FORM.pop(next(iter(_FORM)), None)
        _FORM[key] = history_form(H, L.regno.tolist(), L.boat.tolist()), motor_scores(E, L, date, venue)
    fm, (mo, mx) = _FORM[key]
    for c in ("f10_avg", "f20_st", "c_win_all"):
        L[c] = [fm[(a, b)][c] for a, b in zip(L.regno, L.boat)]
    L["mo60"], L["mx60"] = mo, mx
    L["ex_use"] = exhibit_use(E, L, date)
    L["key"] = date + "_" + venue + "_" + L.race.astype(str)
    L["cls"] = L["class"].map({"A1": 3, "A2": 2, "B1": 1, "B2": 0})
    L["rt"] = rating_strength(L)
    g = L.groupby("key")
    for c in ["nat_win", "loc_win", "motor_2r", "boat_2r", "cls", "weight", "c_win_all", "mo60", "mx60", "rt"]:
        L[c + "_d"] = L[c] - g[c].transform("mean")
    for c in ["f10_avg", "f20_st"]:
        L[c + "_d"] = -(L[c] - g[c].transform("mean"))
    L["exh_d"] = -(L.exhibit_time - g.exhibit_time.transform("mean"))
    L[ft.FEATS] = (L[ft.FEATS].fillna(0) - mu) / sd
    L[ft.MOTOR] = L[ft.MOTOR].fillna(0) / ft.MOTOR_SD
    for i in range(1, 7):
        L[f"lane{i}"] = (L.boat == i).astype(int)
    tide = {}
    L["easy_1"], L["hard_1"] = 0, 0
    if venue == "04":
        for r, dl in L.drop_duplicates("race")[["race", "deadline"]].itertuples(index=False):
            tide[r] = tide_info(date, dl) if dl else (None, np.nan, 0.0, 0, 0)
        L["easy_1"] = [tide[r][3] * (b == 1) for r, b in zip(L.race, L.boat)]
        L["hard_1"] = [tide[r][4] * (b == 1) for r, b in zip(L.race, L.boat)]
    L.attrs["tide"] = tide
    return L


# 6号艇の補正: モデルは6号艇の1着・2着を高めに見積もる(強さに関係なく)。3連単120通りのうち、
# 6号艇が1着の出目を ×0.742、2着の出目を ×0.843 にしてから、合計1に戻す。
# 平和島・多摩川 2024-07〜2026-11 の9,793レース(学習に使っていない期間の確率)で決めた値。
# 前進型の検証で3連単の対数損失 -0.0026(95%区間 -0.0039〜-0.0013)、前半・後半とも改善。
BOAT6_LOGADJ = (-0.298, -0.171)   # (1着, 2着)
_B6 = np.exp(BOAT6_LOGADJ[0] * (PERMS[:, 0] == 5) + BOAT6_LOGADJ[1] * (PERMS[:, 1] == 5))


def boat6_adjust(p):
    q = np.asarray(p, float) * _B6
    return q / q.sum()


# 多摩川のオリジナル展示(一周・直線)の補正。各艇のタイムを「レース平均との差 − 枠のいつもの差 − 本人のいつもの差」にして、
# 速い艇ほど1着・2着・3着の出目を上げる。本人のいつもの差 = 直近30走の(枠補正後の)差の合計 / (走数+10)。
# 多摩川 2023-11〜2026-12 の5,048レースで決めた値。前進型の検証で3連単の対数損失 -0.0093(95%区間 -0.0135〜-0.0049)、前半・後半とも改善。
ORI_OFF = {"lap_time": {1: -0.3467, 2: -0.0691, 3: 0.06, 4: 0.1001, 5: 0.125, 6: 0.1305},
           "straight_time": {1: -0.0938, 2: -0.0139, 3: 0.0181, 4: 0.0283, 5: 0.0305, 6: 0.0306}}
ORI_SD = {"lap_time": 0.2975, "straight_time": 0.0932}
ORI_THETA = np.array([-0.1421, -0.0726, -0.1018, -0.0632, -0.0863, -0.0465])   # (1着, 2着, 3着) × (一周, 直線)
ORI_COLS = ("lap_time", "straight_time")
ORI_SHOW = ("lap_time", "turn_time", "straight_time")   # 取り込んで表示する列(まわり足は補正には使わない)
ORI_HIST = Path("data/original/original05_hist.csv.gz")
_ORI = {}


def ori_history():
    """過去のオリジナル展示(多摩川)。まとめファイル + それ以降の日ごとのファイル。選手ごとに、枠補正後の差を時系列で持つ"""
    files = sorted(Path("data/original").glob("original05_2*.csv"))
    key = (ORI_HIST.stat().st_mtime if ORI_HIST.exists() else 0, len(files), files[-1].stat().st_mtime if files else 0)
    if _ORI.get("key") == key:
        return _ORI["by"]
    frames = []
    if ORI_HIST.exists():
        frames.append(pd.read_csv(ORI_HIST, dtype={"regno": str, "date": str}))
    last = frames[0].date.max() if frames else ""
    for f in files:
        if f.stem[-8:] >= last.replace("-", ""):
            frames.append(pd.read_csv(f, dtype={"regno": str, "date": str}, encoding="utf-8-sig")[["date", "race", "boat", "regno"] + list(ORI_COLS)])
    if not frames:
        _ORI.update(key=key, by={})
        return {}
    O = pd.concat(frames).dropna(subset=list(ORI_COLS)).drop_duplicates(["date", "race", "boat"], keep="last")
    O = O[O.groupby(["date", "race"]).boat.transform("size") >= 5].sort_values(["date", "race", "boat"])
    for c in ORI_COLS:
        O[c] = O[c] - O.groupby(["date", "race"])[c].transform("mean") - O.boat.map(ORI_OFF[c])
    by = {reg: (g.date.to_numpy(), g.race.to_numpy(int), g[list(ORI_COLS)].to_numpy(float)) for reg, g in O.groupby("regno")}
    _ORI.update(key=key, by=by)
    return by


def ori_features(L):
    """L に ori_lap / ori_str(秒。本人・枠のいつもとの差。マイナスが速い)を付ける。一周・直線が5艇以上そろったレースだけ"""
    L["ori_lap"], L["ori_str"] = np.nan, np.nan
    if "lap_time" not in L.columns or L.lap_time.notna().sum() == 0 or (L.venue != "05").any():   # 補正は多摩川だけ(平和島は表示のみ)
        return L
    try:
        by = ori_history()
    except Exception:
        by = {}
    for race, d in L.groupby("race"):
        d = d[d.lap_time.notna() & d.straight_time.notna()]
        if len(d) < 5:
            continue
        for i, r in d.iterrows():
            dev = [r[c] - d[c].mean() - ORI_OFF[c][int(r.boat)] for c in ORI_COLS]
            h = by.get(str(r.regno))
            base = [0.0, 0.0]
            if h is not None:
                ok = (h[0] < r.date) | ((h[0] == r.date) & (h[1] < int(race)))
                v = h[2][ok][-30:]
                base = list(v.sum(0) / (len(v) + 10))
            L.loc[i, "ori_lap"], L.loc[i, "ori_str"] = dev[0] - base[0], dev[1] - base[1]
    return L


def ori_adjust(p, d):
    """d: 1レース6艇(枠順)。ori_lap/ori_str が5艇以上あれば、3連単の確率を補正する"""
    if "ori_lap" not in d.columns or d.ori_lap.notna().sum() < 5:
        return p
    x = np.stack([d.ori_lap.fillna(0).to_numpy(float) / ORI_SD["lap_time"],
                  d.ori_str.fillna(0).to_numpy(float) / ORI_SD["straight_time"]], axis=1)   # 6×2
    a = np.concatenate([x[PERMS[:, k]] for k in range(3)], axis=1) @ ORI_THETA
    q = np.asarray(p, float) * np.exp(a - a.max())
    return q / q.sum()


def kim_second_third(t3, tab, bt, g2):
    """決まり手ごとに、1着の艇が勝ったときの2・3着の確率(決まり手5×120通り、PERMS の順)。tri_probs の2着・3着の部分と同じ式"""
    u = (t3 / bt) ** g2
    pb = tab[1] * u
    pb = pb / pb.sum(2, keepdims=True)
    pc = tab[2] * u
    pc = pc / pc.sum(3, keepdims=True)
    a, b, c = PERMS.T
    return pb[:, a, b] * pc[:, a, b, c]


def predict_venue(L, venue, date):
    pk = pickle.load(open(f"models/v4_{venue}.pkl", "rb"))
    extra = pk["boat_extra"]
    ok = L.groupby("key").boat.transform("count") == 6
    if (~ok).any():
        print(f"  ※出走が6艇でないレースを除外: {sorted(L[~ok].race.unique())}")
    L = L[ok].copy()
    L = ft.predict_boat(pk["boat_models"], L, extra)
    out_tri, race_rows = [], []
    for race, d in L.groupby("race"):
        d = d.sort_values("boat")
        w, t3 = d.win_prob.to_numpy(), d.top3_prob.to_numpy()
        feat = {f"{c}_{b}": float(d.set_index("boat").loc[b, c]) for c in RF for b in range(1, 7)}
        if venue == "04":
            feat["easy"], feat["hard"] = float(d.easy_1.max()), float(d.hard_1.max())
        x = np.array([[feat[c] for c in pk["kimarite_features"]]])
        pkim = np.zeros(len(KIM_NAMES))
        pkim[pk["kimarite_model"].classes_] = pk["kimarite_model"].predict_proba(x)[0]
        p = tri_probs(pkim, w, t3, pk["tables"], pk["bw"], pk["bt"], *pk["gamma"])
        p_raw = p
        p = boat6_adjust(p)
        p0 = p
        if venue == "05":
            p = ori_adjust(p, d)
        # 表示する1着率・3連対率は、3連単ベース(120通りの合計)にそろえる。艇モデルの値より、1号艇が強いレースで実際に近い(検証済み)
        d = d.copy()
        # オリジナル展示の補正を入れる前の1着率・3連対率(補正でどれだけ動いたかの表示用)
        d["win_prob0"] = [float(p0[PERMS[:, 0] == i].sum()) for i in range(6)]
        d["top3_prob0"] = [float(p0[(PERMS == i).any(axis=1)].sum()) for i in range(6)]
        d["win_prob"] = [float(p[PERMS[:, 0] == i].sum()) for i in range(6)]
        d["top3_prob"] = [float(p[(PERMS == i).any(axis=1)].sum()) for i in range(6)]
        d.attrs["p0"] = p0   # 補正前の3連単確率(「展示↑」の目印用)
        # 決まり手ごとの2・3着。6号艇とオリジナル展示の補正も、同じ倍率で掛けておく(「艇×決まり手の予想」用)
        d.attrs["kim23"] = kim_second_third(t3, pk["tables"], pk["bt"], pk["gamma"][1]) * (p / np.clip(p_raw, 1e-15, None))
        race_rows.append((race, d, pkim, p))
    return race_rows, pk


def mando_prob(venue, d, pkim, p):
    """万舟(3連単1万円以上)になる確率。レース前の予想確率から計算(models/mando_*.pkl)"""
    try:
        m = pickle.load(open(f"models/mando_{venue}.pkl", "rb"))
    except FileNotFoundError:
        return None
    from trifecta_lib import PERMS
    cls = d[d.boat == 1]["class"].iloc[0]
    x = {"p1": p[PERMS[:, 0] == 0].sum(), "conf": p.max(), "ent": float(-(p * np.log(np.clip(p, 1e-12, None))).sum()),
         "pk0": pkim[0], "pk1": pkim[1], "pk2": pkim[2], "pk3": pkim[3],
         "rg_early": float(d.race.iloc[0] <= 4), "rg_late": float(d.race.iloc[0] >= 9),
         "A1": float(cls == "A1"), "B": float(cls in ("B1", "B2")),
         "easy": float(d.easy_1.max()), "hard": float(d.hard_1.max())}
    X = pd.DataFrame([x])[m["features"]]
    return float(m["model"].predict_proba((X - m["mu"]) / m["sd"])[0, 1])


def show(venue, date, race_rows, L, show_top):
    nm = NAMES[venue]
    boat_out, tri_out = [], []
    for race, d, pkim, p in race_rows:
        dl = d.deadline.iloc[0]
        line = f"\n【{nm} {race}R】 締切 {dl or '-'}"
        if venue == "04":
            tn, lv, tr, easy, hard = L.attrs["tide"].get(race, (None, np.nan, 0, 0, 0))
            if tn:
                judge = "逃げやすい" if easy else ("逃げにくい" if hard else "判定なし")
                flow = "上げ" if tr > 3 else ("下げ" if tr < -3 else "止まり")
                line += f"   潮: {tn} {lv:.0f}cm({flow}) → {judge}"
        print(line)
        esc = d.win_prob.iloc[0]
        label = "逃げ有力" if esc >= 0.55 else ("逃げ不利" if esc < 0.35 else "拮抗")
        print("  決まり手: " + "  ".join(f"{n}{x*100:.0f}%" for n, x in zip(KIM_NAMES, pkim)) + f"   ▶ 1号艇の1着 {esc*100:.0f}% ({label})")
        mp = mando_prob(venue, d, pkim, p)
        if mp is not None:
            print(f"  万舟(3連単1万円以上)確率: {mp*100:.0f}%  (この場の平均 {17 if venue == '05' else 19}%、目安: 25%以上=万舟が出やすい / 13%以下=出にくい)")
        print(f"  {'艇':<2}{'選手':<10}{'級':<3}{'1着率':>6}{'3連対率':>8}{'展示':>7}{'モーター2率':>9}")
        for _, r in d.iterrows():
            ex = f"{r.exhibit_time:.2f}" if pd.notna(r.exhibit_time) else "  -  "
            print(f"  {int(r.boat):<2}{r['name']:<10}{r['class']:<3}{r.win_prob*100:>5.1f}%{r.top3_prob*100:>7.1f}%{ex:>7}{r.motor_2r:>9.1f}")
            boat_out.append({"date": date, "venue": venue, "race": race, "boat": int(r.boat), "regno": r.regno, "name": r["name"],
                             "class": r["class"], "mando_prob": None if mp is None else round(mp, 4),
                             "win_prob": round(r.win_prob, 4), "top3_prob": round(r.top3_prob, 4),
                             "exhibit_time": r.exhibit_time, "motor_2r": r.motor_2r})
        top = np.argsort(-p)[:show_top]
        print("  3連単: " + "  ".join(f"{COMBO[i]} {p[i]*100:.1f}%" for i in top))
        for rank, i in enumerate(np.argsort(-p)[:30], 1):
            tri_out.append({"date": date, "venue": venue, "race": race, "rank": rank, "combo": COMBO[i], "prob": round(p[i], 5)})
        collect_app(venue, date, race, d, pkim, p, mp, label, L)
    return boat_out, tri_out


APP = {"races": [], "boats": [], "tri": [], "second": [], "third": [], "tri_all": [], "kim23": []}   # tri_all: 120通りすべて(Streamlitの出目入力用)、kim23: 決まり手ごとの2・3着。どちらもJSONには出さない


def condition_tags(venue, race, pkim, p1, mp, easy, date=None):
    """検証で回収率が比較的高かった条件の目印(どれも100%未満。買いの推奨ではない)"""
    tags = []
    if venue == "05":
        if pkim[0] >= 0.40:
            tags.append("逃げ予想40%以上→3連単3点(検証88%)")
        if 0.45 <= p1 < 0.60:
            tags.append("1号艇1着45〜60%→3連単3点(検証90%)")
        if p1 >= 0.60:
            tags.append("1号艇1着60%以上→単勝1点(検証101%)")
    else:
        if p1 >= 0.60 and easy:
            tags.append("1号艇有力+潮が逃げやすい→3連単20点(検証92%)")
        if p1 >= 0.60 and race >= 9:
            tags.append("1号艇有力・9R以降→3連単20点(検証87%)")
    if mp is not None and mp >= 0.25:
        tags.append("万舟注意(25%以上)")
    return tags


def _slit_pct(d):
    if "f20_st" not in d.columns:
        return None
    q = slit_easy_prob(d.sort_values("boat").f20_st.tolist())
    return None if q is None else round(q * 100)


def collect_app(venue, date, race, d, pkim, p, mp, label, L):
    """Webアプリ用のデータ(レース・艇・3連単の上位)を集める"""
    from trifecta_lib import PERMS
    p1 = float(p[PERMS[:, 0] == 0].sum())
    tn, lv, tr, easy, hard = (None, np.nan, 0.0, 0, 0)
    if venue == "04":
        tn, lv, tr, easy, hard = L.attrs["tide"].get(race, (None, np.nan, 0.0, 0, 0))
    top = np.argsort(-p)
    label = "逃げ有力" if p1 >= 0.55 else ("逃げ不利" if p1 < 0.35 else "拮抗")  # 3連単の確率ベース(検証の条件と同じ定義)
    tags = condition_tags(venue, race, pkim, p1, mp, easy, date)
    rid = f"{venue}-{int(race)}"
    APP["races"].append({
        "rid": rid, "venue": venue, "venue_name": NAMES[venue], "race": int(race), "date": date, "deadline": d.deadline.iloc[0] or "",
        "p_nige": round(pkim[0] * 100), "p_sashi": round(pkim[1] * 100), "p_makuri": round(pkim[2] * 100),
        "p_mz": round(pkim[3] * 100), "p_other": round(pkim[4] * 100),
        "p1": round(p1 * 100), "p1_label": label, "mando": None if mp is None else round(mp * 100),
        "tide": "" if not tn else f"{tn} {lv:.0f}cm",
        "tide_judge": "" if not tn else ("逃げやすい" if easy else ("逃げにくい" if hard else "判定なし")),
        "tags": " / ".join(tags), "n_tags": len(tags), "p_slit": _slit_pct(d),
        "top_combo": COMBO[top[0]], "top_prob": round(float(p[top[0]]) * 100, 1),
    })
    for _, r in d.iterrows():
        APP["boats"].append({"rid": rid, "venue": venue, "race": int(race), "boat": int(r.boat), "regno": str(r.regno), "name": r["name"], "class": r["class"],
                             "win": round(r.win_prob * 100, 1), "top3": round(r.top3_prob * 100, 1),
                             "f20_st": None if pd.isna(r.get("f20_st")) else round(float(r.f20_st), 3),
                             "f10": None if pd.isna(r.get("f10_avg")) else round(float(r.f10_avg), 2),
                             "exhibit": None if pd.isna(r.exhibit_time) else float(r.exhibit_time), "motor_2r": float(r.motor_2r),
                             "mo60": round(float(r.mo60), 4), "ex_use": None if pd.isna(r.ex_use) else round(float(r.ex_use), 3),   # 展示の判定の「良い材料」用
                             "lap": None if pd.isna(r.get("lap_time", np.nan)) else float(r.lap_time),
                             "straight": None if pd.isna(r.get("straight_time", np.nan)) else float(r.straight_time),
                             "turn": None if pd.isna(r.get("turn_time", np.nan)) else float(r.turn_time),
                             "win0": round(float(r.get("win_prob0", r.win_prob)) * 100, 1), "top30": round(float(r.get("top3_prob0", r.top3_prob)) * 100, 1),
                             "ori_lap": None if pd.isna(r.get("ori_lap", np.nan)) else round(float(r.ori_lap), 3),
                             "ori_str": None if pd.isna(r.get("ori_str", np.nan)) else round(float(r.ori_str), 3)})
    # 各艇が1着のとき、2着がどの艇になるかの確率(%)
    for a in range(6):
        pa = float(p[PERMS[:, 0] == a].sum())
        for b in range(6):
            if b == a:
                continue
            pb = float(p[(PERMS[:, 0] == a) & (PERMS[:, 1] == b)].sum())
            APP["second"].append({"rid": rid, "first": a + 1, "second": b + 1, "p_first": round(pa * 100, 1),
                                  "prob": round(pb / pa * 100, 1) if pa > 0 else 0.0})
    # 1着・2着が決まったとき、3着がどの艇になるかの確率(%)
    for a in range(6):
        for b in range(6):
            if b == a:
                continue
            pab = float(p[(PERMS[:, 0] == a) & (PERMS[:, 1] == b)].sum())
            for c in range(6):
                if c in (a, b):
                    continue
                pc = float(p[(PERMS[:, 0] == a) & (PERMS[:, 1] == b) & (PERMS[:, 2] == c)].sum())
                APP["third"].append({"rid": rid, "first": a + 1, "second": b + 1, "third": c + 1, "p_pair": round(pab * 100, 2),
                                     "prob": round(pc / pab * 100, 1) if pab > 0 else 0.0})
    # up: オリジナル展示の補正で、確率が何倍になったか(補正なしなら1)
    p0 = d.attrs.get("p0")
    up = p / np.clip(p0, 1e-12, None) if p0 is not None and len(p0) == len(p) else np.ones(len(p))
    for rank, i in enumerate(top, 1):
        APP["tri_all"].append({"rid": rid, "rank": rank, "combo": COMBO[i], "prob": round(float(p[i]) * 100, 3), "up": round(float(up[i]), 3)})
    g23 = d.attrs.get("kim23")
    if g23 is not None:   # k0〜k3: 逃げ・差し・まくり・まくり差しのとき
        APP["kim23"] += [{"rid": rid, "combo": COMBO[i], **{f"k{k}": float(g23[k, i]) for k in range(4)}} for i in range(len(COMBO))]
    for rank, i in enumerate(top[:12], 1):
        APP["tri"].append({"rid": rid, "venue": venue, "race": int(race), "rank": rank, "combo": COMBO[i], "prob": round(float(p[i]) * 100, 2),
                           "up": round(float(up[i]), 3)})


SCEN = []
EXH_FAST, EXH_REST = 1.30, -0.30   # 展示タイム1位の艇/それ以外の艇の、標準的な exh_d(学習データの平均)


def collect_scen(venue, L, date):
    """「展示タイム1位が k号艇」と仮定した予想(k=1..6)。ダッシュボードで切り替えて見る用"""
    from trifecta_lib import PERMS
    for k in range(1, 7):
        L2 = L.copy()
        L2["exh_d"] = np.where(L2.boat == k, EXH_FAST, EXH_REST)
        rr, _ = predict_venue(L2, venue, date)
        for race, d, pkim, p in rr:
            mp = mando_prob(venue, d, pkim, p)
            top = np.argsort(-p)[:12]
            sec = []
            for a in range(6):
                pa = float(p[PERMS[:, 0] == a].sum())
                for b in range(6):
                    if b != a:
                        pb = float(p[(PERMS[:, 0] == a) & (PERMS[:, 1] == b)].sum())
                        sec.append(round(pb / pa * 100, 1) if pa > 0 else 0.0)
            SCEN.append({
                "rid": f"{venue}-{int(race)}", "fast": k,
                "p1": round(float(p[PERMS[:, 0] == 0].sum()) * 100),
                "p_nige": round(pkim[0] * 100), "p_sashi": round(pkim[1] * 100), "p_makuri": round(pkim[2] * 100),
                "p_mz": round(pkim[3] * 100), "p_other": round(pkim[4] * 100),
                "mando": None if mp is None else round(mp * 100),
                "win": ",".join(f"{x*100:.1f}" for x in d.win_prob), "top3": ",".join(f"{x*100:.1f}" for x in d.top3_prob),
                "first": ",".join(f"{float(p[PERMS[:, 0] == a].sum())*100:.1f}" for a in range(6)),
                "sec": ",".join(str(x) for x in sec),
                "tri": ",".join(f"{COMBO[i]}:{p[i]*100:.2f}" for i in top),
            })


def write_app(date, trained):
    import json
    Path("data/app").mkdir(parents=True, exist_ok=True)
    meta = [{"label": "予想日", "value": date}, {"label": "モデルの学習", "value": f"{trained}まで"},
            {"label": "作成", "value": "predict.py(指数v4+潮ルール+モーター成績)"}]
    for k in ("races", "boats", "tri", "second", "third"):
        json.dump({"rows": APP[k], "meta": meta}, open(f"data/app/{k}.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"rows": SCEN, "meta": meta}, open("data/app/scen.json", "w", encoding="utf-8"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date", nargs="?", default=dt.date.today().isoformat())
    ap.add_argument("--venues", nargs="+", default=["04", "05"])
    ap.add_argument("--race", type=int)
    ap.add_argument("--no-before", action="store_true")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    date = a.date
    target = dt.date.fromisoformat(date)
    ymd = target.strftime("%y%m%d")

    if a.update:
        print("■ データ更新")
        update_data(target)
    print("■ 準備: 学習データと特徴量を読み込み中...")
    E, mu, sd = ft.build_dataset()
    H = pd.read_csv("data/history.csv.gz", dtype={"venue": str, "regno": str, "finish": str, "course": str})
    H = H[H.date < date]
    print(f"  成績データ: {H.date.max()} まで / 学習データ: {E.date.max()} まで")

    bpath = Path(f"data/raw/B{ymd}.TXT")
    if not bpath.exists() and not fetchmod.fetch_one("B", target):
        print(f"{date} の番組表がありません(開催なし、または未公開)")
        return
    bent, brace = parse_b(bpath, date)
    all_boat, all_tri = [], []
    for v in a.venues:
        if not any(k[0] == v for k in bent):
            print(f"\n{NAMES[v]}: {date} は開催なし")
            continue
        races = sorted({k[1] for k in bent if k[0] == v})
        if a.race:
            races = [a.race]
            bent_v = {k: d for k, d in bent.items() if not (k[0] == v and k[1] != a.race)}
        else:
            bent_v = bent
        before = {} if a.no_before else get_before(v, target.strftime("%Y%m%d"), races)
        L = build_live(date, v, bent_v, brace, E, H, mu, sd, before)
        if a.check:
            check(E, L, v, date)
            continue
        rr, pk = predict_venue(L, v, date)
        no_exh = L.exhibit_time.isna().all()
        print(f"\n{'='*70}\n■ {NAMES[v]} {date}  ({len(rr)}レース)  モデル学習: {pk['trained_through']}まで"
              + ("  ※展示タイム未取得(展示前の予想)" if no_exh else ""))
        b, t = show(v, date, rr, L, a.top)
        collect_scen(v, L, date)
        all_boat += b
        all_tri += t
    if all_boat:
        pd.DataFrame(all_boat).to_csv(f"data/predict_{target:%Y%m%d}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(all_tri).to_csv(f"data/predict_{target:%Y%m%d}_trifecta.csv", index=False, encoding="utf-8-sig")
        write_app(date, pk["trained_through"])
        print(f"\n出力: data/predict_{target:%Y%m%d}.csv, data/predict_{target:%Y%m%d}_trifecta.csv, data/app/*.json(Webアプリ用)")


def check(E, L, venue, date):
    """当日用の特徴量が、学習データの同じ行の特徴量と一致するか"""
    ref = E[(E.date == date) & (E.venue == venue)].merge(L[["race", "boat"]], on=["race", "boat"])
    cols = ft.FEATS + ft.MOTOR
    m = L.merge(ref[["race", "boat"] + cols], on=["race", "boat"], suffixes=("", "_ref"))
    print(f"\n■ 検証 {NAMES[venue]} {date}: 比較できる艇 {len(m)}")
    print(f"  {'特徴量':<14}{'一致(差<0.02)':>14}{'最大の差':>10}")
    for c in cols:
        d = (m[c] - m[c + "_ref"]).abs()
        print(f"  {c:<14}{(d < 0.02).mean()*100:>13.0f}%{d.max():>10.3f}")


if __name__ == "__main__":
    main()
