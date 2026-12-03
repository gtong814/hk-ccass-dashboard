import os
import time
import requests
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bs4 import BeautifulSoup
from datetime import datetime, timezone, timedelta

# ==========================================
# Configuration
# ==========================================
WATCHLIST = ["0700.HK", "9988.HK", "3690.HK"]
LOOKBACK_DAYS = 20
DATA_DIR = "data"
OUTPUT_HTML = "index.html"

PARTICIPANT_CATEGORIES = {
    # Foreign Custodians (Long-only / ETFs / Sovereign funds)
    "C00019": "Foreign Custodians",  # HSBC
    "C00010": "Foreign Custodians",  # Citibank
    "C00039": "Foreign Custodians",  # Standard Chartered
    "C00100": "Foreign Custodians",  # JPMorgan Chase
    "C00074": "Foreign Custodians",  # Deutsche Bank
    # Foreign Investment Banks (Hedge funds / Quant / Trading)
    "B01451": "Foreign IBs",         # Goldman Sachs
    "B01274": "Foreign IBs",         # Morgan Stanley
    "B01161": "Foreign IBs",         # UBS
    "B01224": "Foreign IBs",         # Merrill Lynch
    "B01345": "Foreign IBs",         # Barclays
    "B01508": "Foreign IBs",         # J.P. Morgan Broking
    # Southbound (Stock Connect)
    "A00003": "Southbound",          # Shanghai-HK Connect
    "A00004": "Southbound",          # Shenzhen-HK Connect
}

def classify_participant(pid: str) -> str:
    return PARTICIPANT_CATEGORIES.get(pid, "Other Brokers / Retail")

# ==========================================
# 1. Price Data & T+2 Alignment
# ==========================================
def load_hk_price_data(ticker: str, days: int) -> pd.DataFrame:
    end_dt = pd.Timestamp.today().normalize()
    start_dt = end_dt - pd.Timedelta(days=int(days * 1.8) + 25)
    df = yf.download(
        ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

def align_ccass_to_trade_date(pivot_shares: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    aligned = pivot_shares.copy()
    aligned.index = pd.to_datetime(aligned.index).normalize()
    settlement_to_trade = {}
    for s_date in aligned.index:
        idx = trading_days.searchsorted(s_date)
        settlement_to_trade[s_date] = trading_days[idx - 2] if idx >= 2 else pd.NaT
    aligned["trade_date"] = aligned.index.map(settlement_to_trade)
    return aligned.dropna(subset=["trade_date"]).set_index("trade_date").sort_index()

# ==========================================
# 2. HKEX CCASS Scraper + Incremental CSV Cache
# ==========================================
def fetch_hkex_ccass_single_day(stock_code: str, target_date: pd.Timestamp) -> pd.DataFrame:
    url = "https://www3.hkexnews.hk/sdw/search/searchsdw.aspx"
    code_5d = str(stock_code).replace(".HK", "").strip().zfill(5)
    date_slash = target_date.strftime("%Y/%m/%d")
    today_str = datetime.now().strftime("%Y%m%d")

    session = requests.Session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": url,
    }
    try:
        resp_get = session.get(url, headers=headers, timeout=15)
        resp_get.raise_for_status()
        soup_get = BeautifulSoup(resp_get.text, "html.parser")
        viewstate = soup_get.find("input", {"id": "__VIEWSTATE"})
        viewstate_gen = soup_get.find("input", {"id": "__VIEWSTATEGENERATOR"})
        if not viewstate or not viewstate_gen:
            return pd.DataFrame()

        payload = {
            "__EVENTTARGET": "btnSearch",
            "__EVENTARGUMENT": "",
            "__VIEWSTATE": viewstate["value"],
            "__VIEWSTATEGENERATOR": viewstate_gen["value"],
            "today": today_str,
            "sortBy": "shareholding",
            "sortDirection": "desc",
            "txtShareholdingDate": date_slash,
            "txtStockCode": code_5d,
            "txtStockName": "",
            "txtParticipantID": "",
            "txtParticipantName": "",
            "btnSearch": "Search",
        }
        resp_post = session.post(url, data=payload, headers=headers, timeout=20)
        resp_post.raise_for_status()
        soup = BeautifulSoup(resp_post.text, "html.parser")
    except Exception as e:
        print(f"Error fetching {code_5d} on {date_slash}: {e}")
        return pd.DataFrame()

    if soup.find("div", class_="search-no-result"):
        return pd.DataFrame()

    total_issued = None
    summary_panel = soup.find("div", id="pnlResultSummary")
    if summary_panel:
        for row in summary_panel.find_all("div", class_="ccass-search-datarow"):
            if "Issued Shares" in row.get_text(" ", strip=True):
                val_div = row.find("div", class_="value")
                if val_div:
                    total_issued = int(val_div.get_text(strip=True).replace(",", ""))
                    break

    table = soup.find("table", class_="table-scroll")
    if not table or not table.find("tbody"):
        return pd.DataFrame()

    records = []
    for tr in table.find("tbody").find_all("tr"):
        pid_td = tr.find("td", class_="col-participant-id")
        shares_td = tr.find("td", class_="col-shareholding")
        pct_td = tr.find("td", class_="col-shareholding-percent")
        if not (pid_td and shares_td):
            continue
        pid = pid_td.find("div", class_="mobile-list-body").get_text(strip=True)
        shares_str = shares_td.find("div", class_="mobile-list-body").get_text(strip=True).replace(",", "")
        pct_str = pct_td.find("div", class_="mobile-list-body").get_text(strip=True).replace("%", "") if pct_td else "0"
        if not shares_str.isdigit():
            continue
        records.append({
            "date": target_date.strftime("%Y-%m-%d"),
            "participant_id": pid,
            "shares": int(shares_str),
            "pct": float(pct_str) if pct_str else 0.0,
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df
    if total_issued is None and df.loc[0, "pct"] > 0:
        total_issued = int(round(df.loc[0, "shares"] / (df.loc[0, "pct"] / 100.0)))
    df["total_issued"] = total_issued
    return df

def load_or_update_ccass_cache(ticker: str, target_dates: pd.DatetimeIndex) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)
    code_5d = ticker.replace(".HK", "").strip().zfill(5)
    cache_path = os.path.join(DATA_DIR, f"{code_5d}_ccass.csv")

    if os.path.exists(cache_path):
        cached_df = pd.read_csv(cache_path)
        existing_dates = set(cached_df["date"].astype(str).unique())
    else:
        cached_df = pd.DataFrame()
        existing_dates = set()

    new_dfs = []
    for d in target_dates:
        d_str = d.strftime("%Y-%m-%d")
        if d_str not in existing_dates:
            print(f"Fetching {ticker} CCASS for {d_str}...")
            df_day = fetch_hkex_ccass_single_day(ticker, d)
            if not df_day.empty:
                new_dfs.append(df_day)
            time.sleep(1.5)  # Respect HKEX rate limits

    if new_dfs:
        combined = pd.concat([cached_df] + new_dfs, ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "participant_id"])
        combined.to_csv(cache_path, index=False)
    else:
        combined = cached_df

    if combined.empty:
        return combined

    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    min_date = target_dates.min()
    return combined[combined["date"] >= min_date].copy()

# ==========================================
# 3. Build Per-Ticker HTML Section
# ==========================================
def build_ticker_section(ticker: str, ccass_df: pd.DataFrame, price_df: pd.DataFrame, is_active: bool) -> str:
    ccass_df["category"] = ccass_df["participant_id"].apply(classify_participant)
    pivot_shares = ccass_df.pivot_table(
        index="date", columns="category", values="shares", aggfunc="sum", fill_value=0
    ).sort_index()
    pivot_shares["CCASS Total"] = pivot_shares.sum(axis=1)

    latest_issued = ccass_df.sort_values("date")["total_issued"].iloc[-1]
    diff_5d = pivot_shares.diff(min(5, len(pivot_shares) - 1)).iloc[-1]
    diff_total = pivot_shares.iloc[-1] - pivot_shares.iloc[0]
    ccass_daily_chg_pct = (pivot_shares["CCASS Total"].diff(1).iloc[-1] / latest_issued) * 100
    latest_settle = pivot_shares.index[-1].strftime("%Y-%m-%d")

    latest_close = price_df["Close"].iloc[-1]
    prev_close = price_df["Close"].iloc[-2]
    price_chg_pct = ((latest_close - prev_close) / prev_close) * 100

    # Alert banner
    if abs(ccass_daily_chg_pct) > 1.0:
        alert_html = f'<div class="alert alert-warn">⚠️ <strong>Abnormal Transfer Alert:</strong> CCASS total changed by <strong>{ccass_daily_chg_pct:+.2f}%</strong> on {latest_settle} (possible ADS conversion, placement, or major shareholder deposit).</div>'
    else:
        alert_html = f'<div class="alert alert-ok">✅ <strong>Normal Flow:</strong> CCASS total daily change is <strong>{ccass_daily_chg_pct:+.2f}%</strong> on {latest_settle}. No abnormal cross-market transfer detected.</div>'

    # Dual-axis Plotly chart (Green Up / Red Down)
    aligned_shares = align_ccass_to_trade_date(pivot_shares, price_df.index)
    cum_net_change = (aligned_shares - aligned_shares.iloc[0]) / 1e6
    common_dates = cum_net_change.index.intersection(price_df.index)
    cum_net_change = cum_net_change.loc[common_dates]
    price_aligned = price_df.loc[common_dates]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Candlestick(
            x=price_aligned.index,
            open=price_aligned["Open"], high=price_aligned["High"],
            low=price_aligned["Low"], close=price_aligned["Close"],
            name="Price (OHLC)",
            increasing_line_color="#26a69a", increasing_fillcolor="rgba(38, 166, 154, 0.7)",
            decreasing_line_color="#ef5350", decreasing_fillcolor="rgba(239, 83, 80, 0.7)",
            opacity=0.85,
        ),
        secondary_y=False,
    )

    line_styles = {
        "Foreign Custodians": {"color": "#29b6f6", "width": 2.5, "dash": "solid"},
        "Foreign IBs":        {"color": "#ffa726", "width": 2.0, "dash": "dot"},
        "Southbound":         {"color": "#ab47bc", "width": 2.5, "dash": "solid"},
    }
    for col, style in line_styles.items():
        if col in cum_net_change.columns:
            fig.add_trace(
                go.Scatter(
                    x=cum_net_change.index, y=cum_net_change[col],
                    mode="lines+markers", name=f"{col} Cum. Net Flow",
                    line=dict(color=style["color"], width=style["width"], dash=style["dash"]),
                    marker=dict(size=5), hovertemplate="%{y:+.2f}M shares",
                ),
                secondary_y=True,
            )

    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)", secondary_y=True)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#161b22", plot_bgcolor="#161b22",
        hovermode="x unified", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=540, margin=dict(l=40, r=40, t=40, b=40),
    )
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="Price (HKD)", secondary_y=False, gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(title_text="Cum. Net Flow (M Shares)", secondary_y=True, showgrid=False, zeroline=False)

    chart_html = fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})

    # Summary Table
    summary_df = pd.DataFrame({
        "Latest Holdings (M)": pivot_shares.iloc[-1] / 1e6,
        "% of Issued": (pivot_shares.iloc[-1] / latest_issued) * 100,
        "5D Net Chg (M)": diff_5d / 1e6,
        "5D % Chg": (diff_5d / latest_issued) * 100,
        f"{LOOKBACK_DAYS}D Net Chg (M)": diff_total / 1e6,
        f"{LOOKBACK_DAYS}D % Chg": (diff_total / latest_issued) * 100,
    })
    order = ["Foreign Custodians", "Foreign IBs", "Southbound", "Other Brokers / Retail", "CCASS Total"]
    summary_df = summary_df.reindex([c for c in order if c in summary_df.index]).round(2)
    table_html = summary_df.to_html(classes="data-table", border=0)

    def fmt_kpi(cat):
        val = diff_5d.get(cat, 0) / 1e6
        pct = (diff_5d.get(cat, 0) / latest_issued) * 100
        cls = "pos" if val >= 0 else "neg"
        return f'<div class="kpi-val {cls}">{val:+.2f}M</div><div class="kpi-sub">{pct:+.3f}% of issued</div>'

    price_cls = "pos" if price_chg_pct >= 0 else "neg"
    display_style = "block" if is_active else "none"
    tab_id = ticker.replace(".", "_")

    return f"""
    <div id="tab_{tab_id}" class="tab-content" style="display: {display_style};">
        {alert_html}
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-title">Foreign Custodians (5D)</div>{fmt_kpi("Foreign Custodians")}</div>
            <div class="kpi-card"><div class="kpi-title">Foreign IBs (5D)</div>{fmt_kpi("Foreign IBs")}</div>
            <div class="kpi-card"><div class="kpi-title">Southbound Connect (5D)</div>{fmt_kpi("Southbound")}</div>
            <div class="kpi-card">
                <div class="kpi-title">{ticker} Last Close</div>
                <div class="kpi-val {price_cls}">HK$ {latest_close:.2f}</div>
                <div class="kpi-sub {price_cls}">{price_chg_pct:+.2f}%</div>
            </div>
        </div>
        <div class="panel">{chart_html}</div>
        <div class="panel">
            <h3 style="margin-top:0;">Holdings & Flow Breakdown</h3>
            {table_html}
        </div>
    </div>
    """

# ==========================================
# 4. Main Pipeline -> index.html
# ==========================================
def main():
    tab_buttons = []
    tab_sections = []

    for idx, ticker in enumerate(WATCHLIST):
        print(f"Processing {ticker}...")
        price_df = load_hk_price_data(ticker, LOOKBACK_DAYS)
        if price_df.empty:
            print(f"Skipping {ticker}: no price data.")
            continue

        recent_days = price_df.index[-LOOKBACK_DAYS:]
        ccass_df = load_or_update_ccass_cache(ticker, recent_days)
        if ccass_df.empty:
            print(f"Skipping {ticker}: no CCASS data.")
            continue

        is_active = len(tab_sections) == 0
        tab_id = ticker.replace(".", "_")
        active_cls = "active" if is_active else ""
        tab_buttons.append(f'<button class="tab-btn {active_cls}" onclick="openTab(\'{tab_id}\', this)">{ticker}</button>')
        tab_sections.append(build_ticker_section(ticker, ccass_df, price_df, is_active))

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HKEX CCASS Foreign vs. Southbound Flow Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }}
        .container {{ max-width: 1280px; margin: 0 auto; }}
        header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 16px; border-bottom: 1px solid #30363d; padding-bottom: 12px; flex-wrap: wrap; gap: 8px; }}
        h1 {{ margin: 0; font-size: 1.45rem; }}
        .meta {{ color: #8b949e; font-size: 0.88rem; }}
        .tabs {{ display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }}
        .tab-btn {{ background: #161b22; color: #8b949e; border: 1px solid #30363d; padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; transition: 0.15s; }}
        .tab-btn:hover {{ color: #e6edf3; border-color: #58a6ff; }}
        .tab-btn.active {{ background: #1f6feb; color: #ffffff; border-color: #1f6feb; }}
        .alert {{ padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 0.92rem; }}
        .alert-ok {{ background: rgba(38, 166, 154, 0.15); border: 1px solid #26a69a; color: #80cbc4; }}
        .alert-warn {{ background: rgba(255, 167, 38, 0.15); border: 1px solid #ffa726; color: #ffcc80; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .kpi-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; }}
        .kpi-title {{ color: #8b949e; font-size: 0.85rem; margin-bottom: 8px; }}
        .kpi-val {{ font-size: 1.4rem; font-weight: 700; }}
        .kpi-sub {{ color: #8b949e; font-size: 0.85rem; margin-top: 4px; }}
        .pos {{ color: #26a69a; }}
        .neg {{ color: #ef5350; }}
        .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 24px; overflow-x: auto; }}
        .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; text-align: right; }}
        .data-table th, .data-table td {{ padding: 10px 12px; border-bottom: 1px solid #30363d; }}
        .data-table th:first-child, .data-table td:first-child {{ text-align: left; }}
        .data-table th {{ color: #8b949e; font-weight: 600; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 HKEX CCASS Foreign vs. Southbound Flow Dashboard</h1>
            <div class="meta">Updated: {hkt_now}</div>
        </header>
        <div class="tabs">{"".join(tab_buttons)}</div>
        {"".join(tab_sections)}
    </div>
    <script>
        function openTab(tabId, btn) {{
            document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            const activeEl = document.getElementById('tab_' + tabId);
            activeEl.style.display = 'block';
            btn.classList.add('active');
            // Trigger Plotly resize so hidden tabs render at full width
            activeEl.querySelectorAll('.plotly-graph-div').forEach(plot => Plotly.Plots.resize(plot));
        }}
    </script>
</body>
</html>"""

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"✅ Generated {OUTPUT_HTML} successfully.")

if __name__ == "__main__":
    main()
