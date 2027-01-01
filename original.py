"""公式サイトの「オリジナル展示データ」(展示航走の1周・まわり足・直線)を取得して保存する。平和島・多摩川。

使い方:
  python original.py                          # 平和島、今日の全12R(日付は実行日)
  python original.py --race 5                 # 平和島、5Rだけ
  python original.py 2026-11-19               # 平和島、日付を指定(平和島のページは「その日」の分しか見られないので、必ず当日中に実行)
  python original.py --watch                  # 平和島、今日の分を、展示が終わったレースから順に、全レースそろうまで20分おきに取りに行く(GitHubの定時実行用)
  python original.py --venue 05               # 多摩川、今日の全12R
  python original.py --venue 05 2026-12-03    # 多摩川、日付を指定(多摩川は過去の日も取れる)
  python original.py --venue 05 --backfill 2025-06-01 2026-12-07   # 多摩川、期間をまとめて取得(取得済みの日は飛ばす)

出力: 平和島 data/original/original_YYYYMMDD.csv、多摩川 data/original/original05_YYYYMMDD.csv (1行=1艇)
  date, race, boat, regno, name, lap_time, lap_speed, turn_time, turn_speed, straight_time, straight_speed
  多摩川のページには時速が無いので、*_speed は空欄。
平和島のページには日付が出ないので、公式サイト(boatrace.jp)の出走表と枠・登番が一致したレースだけ保存する
(開催の無い日に前の開催の分が残っていたり、夜に翌日の出走表へ切り替わっていたりしても、別の日の分として保存しない)。
"""
import csv
import datetime as dt
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

URLS = {"04": "https://www.heiwajima.gr.jp/asp/kyogi/04/sp/yoso05{rr:02d}.htm",
        "05": "https://www.boatrace-tamagawa.com/modules/yosou/oriten.php?day={ymd}&race={rr}&jo=05&if=1"}
RACELIST = "https://www.boatrace.jp/owpc/pc/race/racelist?rno={rr}&jcd={jcd}&hd={ymd}"
UA = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
WAIT = 1.0
JST = dt.timezone(dt.timedelta(hours=9))
OUT = Path("data/original")
COLS = ["date", "race", "boat", "regno", "name", "lap_time", "lap_speed",
        "turn_time", "turn_speed", "straight_time", "straight_speed"]


def out_path(venue, ymd):
    return OUT / (f"original_{ymd}.csv" if venue == "04" else f"original{venue}_{ymd}.csv")


def fetch_html(venue, rr, ymd="", wait=WAIT, timeout=30):
    req = urllib.request.Request(URLS[venue].format(rr=rr, ymd=ymd), headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ""
        raise
    finally:
        time.sleep(wait)


_OFFICIAL = {}


def official_regnos(venue, ymd, rr):
    """公式サイト(boatrace.jp)の出走表の登番を枠順に。その日にそのレースが無ければ(または取れなければ) []"""
    key = (venue, ymd, int(rr))
    if key not in _OFFICIAL:
        req = urllib.request.Request(RACELIST.format(rr=rr, jcd=venue, ymd=ymd), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                html = r.read().decode("utf-8", "replace")
        except Exception:
            html = ""
        finally:
            time.sleep(WAIT)
        regs = list(dict.fromkeys(re.findall(r"toban=(\d{4})", html)))[:6]
        if not regs:
            return []   # 取れなかったときは覚えない(一時的な失敗で、その日ずっと保存できなくならないように)
        _OFFICIAL[key] = regs
    return _OFFICIAL[key]


def same_race(venue, ymd, rr, boats):
    """取れた艇の枠・登番が、その日の公式の出走表と全部一致するか"""
    off = official_regnos(venue, ymd, rr)
    return bool(off) and bool(boats) and all(len(off) >= b["boat"] and off[b["boat"] - 1] == b["regno"] for b in boats)


def load_rows(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def num(s):
    s = re.sub(r"[^0-9.]", "", s or "")
    try:
        return float(s)
    except ValueError:
        return ""


def parse(html):
    """平和島 -> list of dict (1艇=1行)。数字が未掲載(展示前)・欠場の艇は含めない。"""
    if "オリジナルデータ" not in html:
        return []
    rows = []
    for tb in re.findall(r"<tbody>(.*?)</tbody>", html, re.S):
        w = re.search(r'class="waku0(\d)"', tb)
        if not w:
            continue
        trs = re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S)
        if len(trs) < 2:
            continue
        tds1 = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", trs[0], re.S)]
        tds2 = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", trs[1], re.S)]
        # tds1 = [枠, 選手, 1周, 周り足, 直線] / tds2 = [1周, 周り足, 直線](時速)
        if len(tds1) < 5 or len(tds2) < 3:
            continue
        vals = [num(x) for x in tds1[2:5] + tds2[:3]]
        if any(v == "" for v in vals):
            continue
        regno = re.search(r"toban=(\d{4})", tb)
        name = re.search(r'racer_name"><a[^>]*>(.*?)</a>', tb, re.S)
        rows.append({
            "boat": int(w.group(1)),
            "regno": regno.group(1) if regno else "",
            "name": re.sub(r"\s+", "", name.group(1)) if name else "",
            "lap_time": vals[0], "turn_time": vals[1], "straight_time": vals[2],
            "lap_speed": vals[3], "turn_speed": vals[4], "straight_speed": vals[5],
        })
    return rows


def parse_tamagawa(html):
    """多摩川 -> list of dict。表の列: 枠, 選手(級別/登番・名前), 体重, 調整, チルト, 展示, 一周(col7), まわり足(col8), 直線(col9)。
    計測できなかった艇は「-」なので含めない。"""
    if "オリジナル展示データ" not in html:
        return []
    body = re.search(r"<tbody>(.*?)</tbody>", html, re.S)
    if not body:
        return []
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", body.group(1), re.S):
        w = re.search(r"class='col1 waku tei_color(\d)", tr)
        cells = {c: re.sub(r"<[^>]+>", "", v).strip() for c, v in re.findall(r'class=["\'](col[789])[^"\']*["\']>(.*?)</td>', tr, re.S)}
        if not w or len(cells) < 3:
            continue
        vals = [num(cells.get(c, "")) for c in ("col7", "col8", "col9")]
        if any(v == "" for v in vals):
            continue
        regno = re.search(r"toban=(\d{4})", tr)
        name = re.search(r"class='com-rname'><a[^>]*>(.*?)</a>", tr, re.S)
        rows.append({
            "boat": int(w.group(1)),
            "regno": regno.group(1) if regno else "",
            "name": re.sub(r"\s+", "", name.group(1)) if name else "",
            "lap_time": vals[0], "turn_time": vals[1], "straight_time": vals[2],
            "lap_speed": "", "turn_speed": "", "straight_speed": "",
        })
    return rows


def parse_tenji(venue, html):
    """オリジナル展示と同じページに載っている展示タイム -> {艇: {regno, exhibit_time}}。展示前の艇は exhibit_time が空。
    多摩川は表の「展示」(col6)、平和島は2枚目「展示情報」の「展示タイム」(t_time)。多摩川は公式の成績と全艇一致を確認済み(24レース)"""
    if venue == "05":
        body = re.search(r"<tbody>(.*?)</tbody>", html, re.S) if "オリジナル展示データ" in html else None
        blocks, waku, cell = re.findall(r"<tr>(.*?)</tr>", body.group(1), re.S) if body else [], r"class='col1 waku tei_color(\d)", r"class=[\"']col6[^\"']*[\"']>(.*?)</td>"
    else:
        tb = re.search(r'<table[^>]*id="tyoku02"[^>]*>(.*?)</table>', html, re.S)
        blocks, waku, cell = re.findall(r"<tbody>(.*?)</tbody>", tb.group(1), re.S) if tb else [], r'class="waku0(\d)"', r'class="t_time[^"]*"[^>]*>(.*?)</td>'
    out = {}
    for x in blocks:
        w, reg, ex = re.search(waku, x), re.search(r"toban=(\d{4})", x), re.search(cell, x, re.S)
        if not (w and reg and ex):
            continue
        v = num(re.sub(r"<[^>]+>", "", ex.group(1)))
        out[int(w.group(1))] = {"regno": reg.group(1), "exhibit_time": v if v != "" and 5.5 <= v <= 8.5 else ""}
    return out


def run_day(venue, date, only=None, races=None, stop_at_empty=False):
    """1日分を取得して保存。races でレースを絞れる。stop_at_empty なら、まだ展示前のレースに当たったところで止める
    (展示は1Rから順なので、その先も展示前)。戻り値: 取れたレース数"""
    ymd = date.replace("-", "")
    path = out_path(venue, ymd)
    # 既存分は残し、取れたレースだけ入れ替える(途中で何度実行しても、取れたものは消えない)
    old = load_rows(path)
    old_n = Counter(int(r["race"]) for r in old)
    got = {}
    for rr in (races or ([only] if only else range(1, 13))):
        html = fetch_html(venue, rr, ymd)
        boats = parse(html) if venue == "04" else parse_tamagawa(html)
        if boats and venue == "04" and not same_race(venue, ymd, rr, boats):
            print(f"{date} {rr}R 公式の出走表と選手が合わないので保存しない(別の日の分)", flush=True)
            boats = []
        print(f"{date} {rr}R", len(boats), "艇", flush=True)
        if boats:
            if len(boats) >= old_n.get(rr, 0):   # 取れた艇が前より減ったときは、前の分を残す
                got[rr] = [{"date": date, "race": rr, **b} for b in boats]
        elif stop_at_empty:
            break
        elif venue == "05" and rr == 1 and not only and "オリジナル展示データ" not in html:
            break   # 1Rの表が無い日は、開催なしとみなして残りを取りに行かない
    if not got:
        print(f"{date} データなし(開催なし、または展示前)")
        return 0
    rows = [r for r in old if int(r["race"]) not in got]
    for rr in got:
        rows += got[rr]
    rows.sort(key=lambda r: (int(r["race"]), int(r["boat"])))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows), "行")
    return len(got)


def watch(date, until="19:30", max_min=300, every=20):
    """平和島の今日の分を、展示が終わったレースから順に、全レースそろうまで every 分おきに取りに行く。
    GitHub の定時実行は数時間遅れることがあり、平和島のページは夜には翌日分に切り替わって過去の日は見られないので、
    朝から何度か起動して待ち構える。until(日本時間)か、起動から max_min 分で終わる(ジョブの時間制限より前に保存を終えるため)。
    最後の1回だけは、展示前で止めずに残りのレースを全部見に行く(途中のレースが中止でも、その先を取りこぼさない)。"""
    ymd = date.replace("-", "")
    start = dt.datetime.now(JST)
    if start.hour < 8:   # 夜中・早朝に起動した回は、展示が始まるまで何時間も待つだけになるので、次の起動に任せる
        print(f"{date} 平和島 8時前なので何もしない")
        return
    if not official_regnos("04", ymd, 1):
        print(f"{date} 平和島は開催なし")
        return
    end = min(start + dt.timedelta(minutes=max_min),
              dt.datetime.combine(dt.date.fromisoformat(date), dt.time.fromisoformat(until), JST))
    path = out_path("04", ymd)
    while True:
        last = dt.datetime.now(JST) >= end
        before = Counter(int(r["race"]) for r in load_rows(path))
        todo = [rr for rr in range(1, 13) if before.get(rr, 0) < 6]
        if not todo:
            print(f"{date} 平和島 全12Rそろった")
            return
        run_day("04", date, races=todo, stop_at_empty=not last)
        after = Counter(int(r["race"]) for r in load_rows(path))
        if last:
            print(f"{date} 平和島 終了時刻。取れたレース: {len(after)}/12")
            return
        if after == before and all(after.get(rr, 0) >= 5 for rr in range(1, 13)):
            print(f"{date} 平和島 全レース取れた(欠場の艇を除く)")
            return
        time.sleep(every * 60)


def main():
    args = sys.argv[1:]
    only, venue, back = None, "04", None
    if "--watch" in args:
        watch(dt.datetime.now(JST).date().isoformat())
        return
    if "--race" in args:
        i = args.index("--race")
        only = int(args[i + 1])
        del args[i:i + 2]
    if "--venue" in args:
        i = args.index("--venue")
        venue = args[i + 1]
        del args[i:i + 2]
    if venue not in URLS:
        sys.exit(f"--venue は {', '.join(URLS)} のどれか")
    if "--backfill" in args:
        i = args.index("--backfill")
        back = (dt.date.fromisoformat(args[i + 1]), dt.date.fromisoformat(args[i + 2]))
        del args[i:i + 3]
    if back:
        if venue == "04":
            sys.exit("平和島のページは過去の日を取れないので、--backfill は多摩川(--venue 05)だけ")
        d = back[0]
        while d <= back[1]:
            ymd = d.strftime("%Y%m%d")
            if not out_path(venue, ymd).exists():
                run_day(venue, d.isoformat())
            d += dt.timedelta(days=1)
        return
    date = args[0] if args else dt.datetime.now(JST).date().isoformat()   # 日本時間の今日(GitHubのサーバーはUTCなので)
    run_day(venue, date, only)


if __name__ == "__main__":
    main()
