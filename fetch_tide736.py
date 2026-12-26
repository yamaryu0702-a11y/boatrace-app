"""tide736.net(潮見表・タイドグラフ)の月間データを取得して data/tide736/ に保存する。

20分ごとの潮位(cm)と潮名が入っている。観測地点は東京都の 羽田(3) と 芝浦(2)。
1か月=1リクエスト。月間データは30日分までしか返らないので、31日は1日単位で取って {地点}_{YYYYMMDD}.json に保存する。
取得済みのファイルは飛ばす。間隔を空けて取得する。Windows・Linux(GitHub Actions / Streamlit Cloud)の両方で動く(urllib を使う)。
使い方: python fetch_tide736.py 2023-11 2026-11
"""
import calendar
import json
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("data/tide736")
PORTS = {3: "haneda", 2: "shibaura"}
URL = "https://tide736.net/api/get_tide.php?pc=13&hc={hc}&yr={y}&mn={m}&dy={d}&rg={rg}"
UA = "Mozilla/5.0 (tide fetch for personal analysis)"


def months(a, b):
    y, m = map(int, a.split("-"))
    y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def get(hc, y, m, d, rg):
    """潮のデータ(日付 -> 内容)。失敗したら None"""
    try:
        req = urllib.request.Request(URL.format(hc=hc, y=y, m=m, d=d, rg=rg), headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print("失敗", hc, y, m, d, rg, type(e).__name__, e, flush=True)
        return None
    finally:
        time.sleep(2)
    if j.get("status") != 1:
        print("失敗", hc, y, m, d, rg, j.get("message"), flush=True)
        return None
    return j["tide"]["chart"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = sys.argv[1], sys.argv[2]
    for y, m in months(a, b):
        for hc, name in PORTS.items():
            p = OUT / f"{name}_{y}{m:02d}.json"
            if p.exists():
                have = set(json.loads(p.read_text(encoding="utf-8")))
            else:
                chart = get(hc, y, m, 1, "month")
                if chart is None:
                    continue
                p.write_text(json.dumps(chart, ensure_ascii=False), encoding="utf-8")
                have = set(chart)
                print("ok", name, y, m, f"{len(chart)}日分", flush=True)
            # 月間データに入っていない日(たいてい31日)を1日単位で補う
            for d in range(1, calendar.monthrange(y, m)[1] + 1):
                day = f"{y}-{m:02d}-{d:02d}"
                q = OUT / f"{name}_{y}{m:02d}{d:02d}.json"
                if day in have or q.exists():
                    continue
                chart = get(hc, y, m, d, "day")
                if chart is not None:
                    q.write_text(json.dumps(chart, ensure_ascii=False), encoding="utf-8")
                    print("ok", name, day, flush=True)


if __name__ == "__main__":
    main()
