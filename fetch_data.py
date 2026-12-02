"""Download S&P 500 (^GSPC) and VIX (^VIX) daily closes from Yahoo Finance,
align on date, and write data/spx_vix.csv.

Usage: python fetch_data.py   (only needs the Python standard library)
"""
import json, os, time, urllib.request, datetime

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "spx_vix.csv")


def get(sym):
    """Daily closes for one symbol since 1990, as a {date: close} dict."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=631152000&period2={int(time.time()) + 86400}&interval=1d"
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))["chart"]["result"][0]
    d = [datetime.datetime.utcfromtimestamp(t).strftime("%Y-%m-%d") for t in r["timestamp"]]
    c = r["indicators"]["quote"][0]["close"]
    return {a: b for a, b in zip(d, c) if b is not None}


s, v = get("%5EGSPC"), get("%5EVIX")
days = sorted(set(s) & set(v))  # dates where both series have a close

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write("date,spx,vix\n")
    for d in days:
        f.write(f"{d},{s[d]:.4f},{v[d]:.4f}\n")

print(len(days), "rows", days[0], "->", days[-1], "last SPX", s[days[-1]], "VIX", v[days[-1]])
