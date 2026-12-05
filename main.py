"""EGX daily report: indicators + charts for the tickers in tickers.txt."""
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"


def fetch(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=False)
    if df.empty:
        raise ValueError("no data returned")
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.index.tz is not None:  # Cairo DST has non-existent midnights
        df = df.tz_localize(None)
    return df.resample(rule).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    for n in (50, 100, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss)
    d["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    typical = (d["High"] + d["Low"] + c) / 3
    volume = d["Volume"].rolling(20).sum()
    d["VWAP20"] = (typical * d["Volume"]).rolling(20).sum() / volume.where(volume > 0)
    d["Support20"] = d["Low"].rolling(20).min()
    d["Resist20"] = d["High"].rolling(20).max()
    return d


def chart(d: pd.DataFrame, title: str, path: Path) -> None:
    v = d.tail(180)
    fig, (a, b, m) = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1, 1]})
    for col in ("Close", "SMA50", "SMA100", "SMA200", "VWAP20"):
        if v[col].notna().any():
            a.plot(v.index, v[col], label=col, linewidth=2 if col == "Close" else 1)
    last = v.iloc[-1]
    for col, color in (("Support20", "green"), ("Resist20", "red")):
        if pd.notna(last[col]):
            a.axhline(last[col], color=color, linestyle="--", linewidth=1, label=col)
    a.set_title(title)
    a.legend(loc="upper left", ncol=4, fontsize=8)
    b.plot(v.index, v["RSI"], color="purple")
    b.axhline(70, color="red", linewidth=0.8)
    b.axhline(30, color="green", linewidth=0.8)
    b.set_ylim(0, 100)
    b.set_ylabel("RSI")
    m.plot(v.index, v["MACD"], label="MACD")
    m.plot(v.index, v["Signal"], label="Signal")
    m.axhline(0, color="gray", linewidth=0.8)
    m.legend(loc="upper left", fontsize=8)
    for ax in (a, b, m):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt(x) -> str:
    return "-" if pd.isna(x) else f"{x:,.2f}"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tickers = [t.strip() for t in (ROOT / "tickers.txt").read_text().splitlines()
               if t.strip() and not t.startswith("#")]
    rows, images, errors = [], [], []
    for t in tickers:
        try:
            daily = fetch(t)
            frames = {"daily": daily,
                      "weekly": resample(daily, "W-THU"),
                      "monthly": resample(daily, "ME")}
            for name, frame in frames.items():
                d = add_indicators(frame)
                chart(d, f"{t} - {name}", OUT / f"{t}_{name}.png")
                r = d.iloc[-1]
                rows.append(
                    f"| {t} | {name} | {daily.index[-1]:%Y-%m-%d} | " + " | ".join(
                        fmt(r[k]) for k in ("Close", "RSI", "MACD", "Signal", "SMA50",
                                            "SMA100", "SMA200", "VWAP20",
                                            "Support20", "Resist20")) + " |")
            images.append(f"## {t}\n" + "\n".join(
                f"![{t} {n}](reports/{t}_{n}.png)" for n in frames))
        except Exception as e:  # keep going if one ticker fails
            errors.append(f"- {t}: {e}")
    if not rows:
        raise SystemExit("All tickers failed:\n" + "\n".join(errors))

    header = ("| Ticker | Frame | Last data | Close | RSI | MACD | Signal | SMA50 | SMA100 | "
              "SMA200 | VWAP20 | Support20 | Resist20 |\n" + "|---" * 13 + "|")
    text = [f"# EGX Daily Report",
            f"Updated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
            "Data: Yahoo Finance (may be delayed or incomplete). Not investment advice.",
            header + "\n" + "\n".join(rows), *images]
    if errors:
        text.append("## Errors\n" + "\n".join(errors))
    (ROOT / "REPORT.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
