"""Download one of the paper's daily data sets from Yahoo Finance and write its daily log returns.

  python src/get_data.py idx fx it fi ph st        # any subset; writes data/<set>_returns.csv

A data set is a group of markets that the generator learns together:
  idx  S&P 500, VIX, gold futures        fx  euro, yen, pound against the US dollar
  it   Microsoft, Alphabet, Nvidia, Apple    fi  JPMorgan, Deutsche Bank, UBS, HSBC
  ph   Pfizer, Johnson & Johnson, AstraZeneca, Novartis    st  Procter & Gamble, Nestle, Coca-Cola, Unilever
These are the tickers of Table 3 in the SOCK paper (arXiv 2606.05138).

What is written
  data/<set>_prices.csv    daily closing prices as downloaded (adjusted for splits and dividends; for indices,
                           futures and currencies there is nothing to adjust)
  data/<set>_returns.csv   log returns, log(P_t / P_t-1), 2009-01-01 to 2024-12-31
  data/<set>_info.json     tickers, download time, number of days, days dropped, largest moves

Rule for missing days: only days on which EVERY market of the set has a close are kept, so the returns file has
no gaps. The few dropped days are counted in the info file.

If Yahoo cannot be reached from this machine, run this script on another machine and copy the data folder, or pass
your own price table:   python src/get_data.py myset --csv prices.csv     (first column dates, then one column per market)
"""
import argparse, json, os, sys, datetime, time
import numpy as np, pandas as pd

SETS = {
    "idx": ["^GSPC", "^VIX", "GC=F"],
    "fx": ["EURUSD=X", "JPYUSD=X", "GBPUSD=X"],
    "it": ["MSFT", "GOOGL", "NVDA", "AAPL"],
    "fi": ["JPM", "DB", "UBS", "HSBC"],
    "ph": ["PFE", "JNJ", "AZN", "NVS"],
    "st": ["PG", "NSRGY", "KO", "UL"],
}
NAMES = {"^GSPC": "sp500", "^VIX": "vix", "GC=F": "gold", "EURUSD=X": "eurusd", "JPYUSD=X": "jpyusd", "GBPUSD=X": "gbpusd"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean_index(s):
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = s.copy(); s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")]


def from_yahoo(tickers, start, end):
    import yfinance as yf
    out = {}
    try:
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=1)
        else:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        for t in tickers:
            if t in close.columns and close[t].notna().sum() > 100:
                out[t] = clean_index(close[t])
    except Exception as e:
        print(f"   joint download failed ({type(e).__name__}: {e}); trying one ticker at a time")
    for t in tickers:
        for attempt in range(3):                                   # one ticker at a time, up to three tries
            if t in out:
                break
            try:
                h = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
                if "Close" in h and h["Close"].notna().sum() > 100:
                    out[t] = clean_index(h["Close"])
            except Exception as e:
                print(f"   {t}: {type(e).__name__}: {e}")
            if t not in out:
                time.sleep(10)
        if t not in out:
            raise SystemExit(f"no usable prices for {t} from Yahoo Finance")
    return pd.DataFrame(out)[tickers]


def build(name, prices, tickers, source, first="2009-01-01", last="2024-12-31"):
    prices = prices.sort_index().astype(float)
    prices = prices.where(prices > 0)                              # a price of zero or below is a data error
    n_raw = int(prices.loc[first:last].notna().any(axis=1).sum())
    px = prices.dropna(how="any")                                  # days on which every market has a close
    ret = np.log(px).diff().dropna()
    ret = ret.loc[first:last]
    ret.columns = [NAMES.get(c, str(c).lower().replace("=", "").replace("^", "")) for c in ret.columns]
    ret.index.name = "date"
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    px.loc[:last].to_csv(os.path.join(ROOT, "data", f"{name}_prices.csv"), float_format="%.10g")
    ret.to_csv(os.path.join(ROOT, "data", f"{name}_returns.csv"), float_format="%.12g")
    big = {c: {"largest_up": float(ret[c].max()), "on": str(ret[c].idxmax().date()), "largest_down": float(ret[c].min()), "on_": str(ret[c].idxmin().date())} for c in ret.columns}
    info = dict(set=name, tickers=list(tickers), markets=list(ret.columns), source=source, downloaded=datetime.datetime.now().isoformat(timespec="seconds"),
                first_day=str(ret.index[0].date()), last_day=str(ret.index[-1].date()), days=int(len(ret)),
                training_days=int((ret.index <= "2016-12-31").sum()), test_days=int((ret.index > "2016-12-31").sum()),
                days_dropped_because_one_market_had_no_close=int(n_raw - len(ret)), daily_sd=ret.std().round(6).to_dict(),
                share_of_days_without_any_change=(ret == 0).mean().round(4).to_dict(), largest_moves=big)
    json.dump(info, open(os.path.join(ROOT, "data", f"{name}_info.json"), "w"), indent=2)
    print(f"{name}: {info['days']} days ({info['first_day']} to {info['last_day']}), training {info['training_days']}, test {info['test_days']}, "
          f"dropped {info['days_dropped_because_one_market_had_no_close']}; markets {info['markets']}")
    for c in ret.columns:                                          # a warning only: nothing is removed or changed
        big_move = ret[c].abs().max(); typical = ret[c].std()
        if big_move > 15 * typical:
            print(f"   CHECK {c}: largest daily move {100 * big_move:.1f}% on {ret[c].abs().idxmax().date()} is {big_move / typical:.0f} times the usual size; "
                  f"look at it in data/{name}_prices.csv")
        if (ret[c] == 0).mean() > 0.05:
            print(f"   CHECK {c}: {100 * (ret[c] == 0).mean():.0f}% of the days show exactly no change; the prices may be stored with too few digits")
    if info["days"] < 3500 or info["days_dropped_because_one_market_had_no_close"] > 400:
        print(f"   CHECK {name}: fewer days than expected (about 3,900 to 4,200 for 2009 to 2024); one market may have gaps")
    return ret


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+"); ap.add_argument("--csv", default=None); ap.add_argument("--columns", nargs="+", default=None)
    a = ap.parse_args()
    for s in a.sets:
        if a.csv:
            p = pd.read_csv(a.csv, parse_dates=[0], index_col=0)
            p = p[a.columns] if a.columns else p.select_dtypes("number")
            build(s, p, list(p.columns), f"file {os.path.basename(a.csv)}")
        else:
            if s not in SETS:
                raise SystemExit(f"unknown set {s}; known: {', '.join(SETS)}")
            build(s, from_yahoo(SETS[s], "2008-12-15", "2025-01-01"), SETS[s], "Yahoo Finance via yfinance")
