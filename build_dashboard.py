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

# 修復：統一使用繁體中文分類名稱，與下方圖表及表格對齊
PARTICIPANT_CATEGORIES = {
    # 外資託管行 (Long-only / ETFs / Sovereign funds)
    "C00019": "外資託管行",  # HSBC
    "C00010": "外資託管行",  # Citibank
    "C00039": "外資託管行",  # Standard Chartered
    "C00100": "外資託管行",  # JPMorgan Chase
    "C00074": "外資託管行",  # Deutsche Bank
    # 外資投行 (Hedge funds / Quant / Trading)
    "B01451": "外資投行",    # Goldman Sachs
    "B01274": "外資投行",    # Morgan Stanley
    "B01161": "外資投行",    # UBS
    "B01224": "外資投行",    # Merrill Lynch
    "B01345": "外資投行",    # Barclays
    "B01508": "外資投行",    # J.P. Morgan Broking
    # 北水 (港股通)
    "A00003": "北水(港股通)",  # 滬港通
    "A00004": "北水(港股通)",  # 深港通
}

def classify_participant(pid: str) -> str:
    return PARTICIPANT_CATEGORIES.get(pid, "其他券商/散戶")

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
# 2. HKEX CCASS Scraper (共用 Session + 熔斷保護)
# ==========================================
HKEX_URL = "https://www3.hkexnews.hk/sdw/search/searchsdw.aspx"
HKEX_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": HKEX_URL,
}

def init_hkex_session() -> tuple[requests.Session, str, str] | None:
    """只做一次 GET 取得 __VIEWSTATE，減少一半請求"""
    session = requests.Session()
    session.headers.update(HKEX_HEADERS)
    try:
        resp = session.get(HKEX_URL, timeout=(5, 12))
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        vs = soup.find("input", {"id": "__VIEWSTATE"})
        vsg = soup.find("input", {"id": "__VIEWSTATEGENERATOR"})
        if not vs or not vsg:
            print("⚠️ 無法取得 HKEX __VIEWSTATE", flush=True)
            return None
        return session, vs["value"], vsg["value"]
    except Exception as e:
        print(f"⚠️ 初始化 HKEX 連線失敗：{e}", flush=True)
        return None

def fetch_hkex_ccass_single_day(
    session: requests.Session,
    viewstate: str,
    viewstate_gen: str,
    stock_code: str,
    target_date: pd.Timestamp,
) -> tuple[pd.DataFrame, bool]:
    """回傳 (DataFrame, 是否發生網路錯誤)"""
    code_5d = str(stock_code).replace(".HK", "").strip().zfill(5)
    date_slash = target_date.strftime("%Y/%m/%d")
    today_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")

    payload = {
        "__EVENTTARGET": "btnSearch",
        "__EVENTARGUMENT": "",
        "__VIEWSTATE": viewstate,
        "__VIEWSTATEGENERATOR": viewstate_gen,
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
    try:
        resp_post = session.post(HKEX_URL, data=payload, timeout=(5, 12))
        resp_post.raise_for_status()
        soup = BeautifulSoup(resp_post.text, "html.parser")
    except Exception as e:
        print(f"  ❌ 抓取 {code_5d} ({date_slash}) 失敗：{e}", flush=True)
        return pd.DataFrame(), True

    if soup.find("div", class_="search-no-result"):
        return pd.DataFrame(), False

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
        return pd.DataFrame(), False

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
        return df, False
    if total_issued is None and df.loc[0, "pct"] > 0:
        total_issued = int(round(df.loc[0, "shares"] / (df.loc[0, "pct"] / 100.0)))
    df["total_issued"] = total_issued
    return df, False

def load_or_update_ccass_cache(
    ticker: str,
    target_dates: pd.DatetimeIndex,
    hkex_ctx: tuple[requests.Session, str, str] | None,
) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)
    code_5d = ticker.replace(".HK", "").strip().zfill(5)
    cache_path = os.path.join(DATA_DIR, f"{code_5d}_ccass.csv")

    if os.path.exists(cache_path):
        cached_df = pd.read_csv(cache_path)
        existing_dates = set(cached_df["date"].astype(str).unique())
    else:
        cached_df = pd.DataFrame()
        existing_dates = set()

    missing_dates = [d for d in target_dates if d.strftime("%Y-%m-%d") not in existing_dates]
    new_dfs = []

    if missing_dates and hkex_ctx is not None:
        session, vs, vsg = hkex_ctx
        consecutive_errors = 0
        for idx, d in enumerate(missing_dates, start=1):
            d_str = d.strftime("%Y-%m-%d")
            print(f"  [{idx}/{len(missing_dates)}] 抓取 {ticker} CCASS ({d_str})...", flush=True)
            df_day, is_err = fetch_hkex_ccass_single_day(session, vs, vsg, ticker, d)
            if is_err:
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print(f"  🛑 {ticker} 連續 3 次連線失敗，啟動熔斷略過剩餘日期。", flush=True)
                    break
            else:
                consecutive_errors = 0
                if not df_day.empty:
                    new_dfs.append(df_day)
            time.sleep(0.8)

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
# 3. 建立單一股票 HTML 區塊 + 彙總指標
# ==========================================
def build_ticker_section(ticker: str, ccass_df: pd.DataFrame, price_df: pd.DataFrame) -> tuple[str, dict]:
    ccass_df["category"] = ccass_df["participant_id"].apply(classify_participant)
    pivot_shares = ccass_df.pivot_table(
        index="date", columns="category", values="shares", aggfunc="sum", fill_value=0
    ).sort_index()
    pivot_shares["CCASS總持股"] = pivot_shares.sum(axis=1)

    latest_issued = ccass_df.sort_values("date")["total_issued"].iloc[-1]
    diff_5d = pivot_shares.diff(min(5, max(1, len(pivot_shares) - 1))).iloc[-1] if len(pivot_shares) > 1 else pivot_shares.iloc[-1] * 0
    diff_total = pivot_shares.iloc[-1] - pivot_shares.iloc[0]
    ccass_daily_chg_pct = (pivot_shares["CCASS總持股"].diff(1).iloc[-1] / latest_issued) * 100 if len(pivot_shares) > 1 else 0.0
    latest_settle = pivot_shares.index[-1].strftime("%Y-%m-%d")

    latest_close = price_df["Close"].iloc[-1]
    prev_close = price_df["Close"].iloc[-2] if len(price_df) > 1 else latest_close
    price_chg_pct = ((latest_close - prev_close) / prev_close) * 100

    fc_5d_m = diff_5d.get("外資託管行", 0) / 1e6
    fc_5d_pct = (diff_5d.get("外資託管行", 0) / latest_issued) * 100
    ib_5d_pct = (diff_5d.get("外資投行", 0) / latest_issued) * 100
    sb_5d_pct = (diff_5d.get("北水(港股通)", 0) / latest_issued) * 100
    is_abnormal = abs(ccass_daily_chg_pct) > 1.0

    metrics = {
        "ticker": ticker,
        "tab_id": ticker.replace(".", "_"),
        "close": latest_close,
        "price_chg_pct": price_chg_pct,
        "fc_5d_m": fc_5d_m,
        "fc_5d_pct": fc_5d_pct,
        "ib_5d_pct": ib_5d_pct,
        "sb_5d_pct": sb_5d_pct,
        "is_abnormal": is_abnormal,
        "ccass_daily_chg_pct": ccass_daily_chg_pct,
    }

    if is_abnormal:
        alert_html = f'<div class="alert alert-warn">⚠️ <strong>異常籌碼預警：</strong>最新結算日 ({latest_settle}) CCASS 總持股單日變動 <strong>{ccass_daily_chg_pct:+.2f}%</strong>，可能涉及 ADS 轉倉、配股或大股東存倉。</div>'
    else:
        alert_html = f'<div class="alert alert-ok">✅ <strong>籌碼狀態正常：</strong>最新結算日 ({latest_settle}) CCASS 總持股單日變動 <strong>{ccass_daily_chg_pct:+.2f}%</strong>，無明顯跨市場轉倉異動。</div>'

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
            name="股價 (OHLC)",
            increasing_line_color="#26a69a", increasing_fillcolor="rgba(38, 166, 154, 0.7)",
            decreasing_line_color="#ef5350", decreasing_fillcolor="rgba(239, 83, 80, 0.7)",
            opacity=0.85,
        ),
        secondary_y=False,
    )

    line_styles = {
        "外資託管行": {"color": "#29b6f6", "width": 2.5, "dash": "solid"},
        "外資投行":   {"color": "#ffa726", "width": 2.0, "dash": "dot"},
        "北水(港股通)": {"color": "#ab47bc", "width": 2.5, "dash": "solid"},
    }
    for col, style in line_styles.items():
        if col in cum_net_change.columns:
            fig.add_trace(
                go.Scatter(
                    x=cum_net_change.index, y=cum_net_change[col],
                    mode="lines+markers", name=f"{col} 累計淨增減",
                    line=dict(color=style["color"], width=style["width"], dash=style["dash"]),
                    marker=dict(size=5), hovertemplate="%{y:+.2f} 百萬股",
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
    fig.update_yaxes(title_text="股價 (HKD)", secondary_y=False, gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(title_text="累計淨增減 (百萬股)", secondary_y=True, showgrid=False, zeroline=False)

    chart_html = fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})

    summary_df = pd.DataFrame({
        "最新持股 (百萬股)": pivot_shares.iloc[-1] / 1e6,
        "佔總股本 (%)": (pivot_shares.iloc[-1] / latest_issued) * 100,
        "5日淨增減 (百萬股)": diff_5d / 1e6,
        "5日佔比變動 (%)": (diff_5d / latest_issued) * 100,
        f"近{LOOKBACK_DAYS}日淨增減 (百萬股)": diff_total / 1e6,
        f"近{LOOKBACK_DAYS}日佔比變動 (%)": (diff_total / latest_issued) * 100,
    })
    order = ["外資託管行", "外資投行", "北水(港股通)", "其他券商/散戶", "CCASS總持股"]
    summary_df = summary_df.reindex([c for c in order if c in summary_df.index]).round(2)
    table_html = summary_df.to_html(classes="data-table", border=0)

    def fmt_kpi(cat):
        val = diff_5d.get(cat, 0) / 1e6
        pct = (diff_5d.get(cat, 0) / latest_issued) * 100
        cls = "pos" if val >= 0 else "neg"
        return f'<div class="kpi-val {cls}">{val:+.2f} M 股</div><div class="kpi-sub">{pct:+.3f}% 總股本</div>'

    price_cls = "pos" if price_chg_pct >= 0 else "neg"
    tab_id = metrics["tab_id"]

    section_html = f"""
    <div id="tab_{tab_id}" class="tab-content" style="display: {{DISPLAY_STYLE}};">
        {alert_html}
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-title">外資託管行 (5日淨變動)</div>{fmt_kpi("外資託管行")}</div>
            <div class="kpi-card"><div class="kpi-title">外資投行 (5日淨變動)</div>{fmt_kpi("外資投行")}</div>
            <div class="kpi-card"><div class="kpi-title">北水 港股通 (5日淨變動)</div>{fmt_kpi("北水(港股通)")}</div>
            <div class="kpi-card">
                <div class="kpi-title">{ticker} 最新收市價</div>
                <div class="kpi-val {price_cls}">HK$ {latest_close:.2f}</div>
                <div class="kpi-sub {price_cls}">{price_chg_pct:+.2f}%</div>
            </div>
        </div>
        <div class="panel">{chart_html}</div>
        <div class="panel">
            <h3 style="margin-top:0;">📋 各類資金持股與變動明細</h3>
            {table_html}
        </div>
    </div>
    """
    return section_html, metrics

def build_master_summary_table(ranked_items: list[dict]) -> str:
    rows_html = []
    for rank, item in enumerate(ranked_items, start=1):
        m = item["metrics"]
        fc_cls = "pos" if m["fc_5d_pct"] >= 0 else "neg"
        ib_cls = "pos" if m["ib_5d_pct"] >= 0 else "neg"
        sb_cls = "pos" if m["sb_5d_pct"] >= 0 else "neg"
        px_cls = "pos" if m["price_chg_pct"] >= 0 else "neg"
        status_badge = (
            f'<span class="badge badge-warn">⚠️ 異常 {m["ccass_daily_chg_pct"]:+.2f}%</span>'
            if m["is_abnormal"]
            else '<span class="badge badge-ok">正常</span>'
        )
        rows_html.append(f"""
        <tr class="clickable-row" onclick="jumpToTab('{m['tab_id']}')">
            <td>#{rank}</td>
            <td><strong>{m['ticker']}</strong></td>
            <td class="{fc_cls}"><strong>{m['fc_5d_pct']:+.3f}%</strong></td>
            <td class="{fc_cls}">{m['fc_5d_m']:+.2f} M</td>
            <td class="{ib_cls}">{m['ib_5d_pct']:+.3f}%</td>
            <td class="{sb_cls}">{m['sb_5d_pct']:+.3f}%</td>
            <td>HK$ {m['close']:.2f} <span class="{px_cls}">({m['price_chg_pct']:+.2f}%)</span></td>
            <td>{status_badge}</td>
        </tr>""")

    return f"""
    <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
            <h3 style="margin:0;">🏆 觀察清單總覽排名 — 按外資託管行 5 日淨增持 (% 總股本)</h3>
            <span class="meta">點擊任意一列即可跳轉至個股圖表</span>
        </div>
        <table class="data-table">
            <thead>
                <tr>
                    <th>排名</th>
                    <th>代號</th>
                    <th>外資託管行 (5日%)</th>
                    <th>外資託管行 (5日股數)</th>
                    <th>外資投行 (5日%)</th>
                    <th>北水港股通 (5日%)</th>
                    <th>最新收市價</th>
                    <th>CCASS 狀態</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows_html)}
            </tbody>
        </table>
    </div>"""

# ==========================================
# 4. 主流程 -> 輸出 index.html
# ==========================================
def main():
    items = []
    hkex_ctx = init_hkex_session()

    for ticker in WATCHLIST:
        print(f"正在處理 {ticker}...", flush=True)
        price_df = load_hk_price_data(ticker, LOOKBACK_DAYS)
        if price_df.empty:
            print(f"略過 {ticker}：無股價數據。", flush=True)
            continue

        recent_days = price_df.index[-LOOKBACK_DAYS:]
        ccass_df = load_or_update_ccass_cache(ticker, recent_days, hkex_ctx)
        if ccass_df.empty:
            print(f"略過 {ticker}：無 CCASS 數據。", flush=True)
            continue

        section_html, metrics = build_ticker_section(ticker, ccass_df, price_df)
        items.append({"html": section_html, "metrics": metrics})

    if not items:
        print("❌ 沒有可用的股票數據，無法生成儀表板。", flush=True)
        return

    items.sort(key=lambda x: x["metrics"]["fc_5d_pct"], reverse=True)

    master_table_html = build_master_summary_table(items)
    tab_buttons = []
    tab_sections = []

    for idx, item in enumerate(items):
        is_active = idx == 0
        m = item["metrics"]
        active_cls = "active" if is_active else ""
        display_style = "block" if is_active else "none"

        tab_buttons.append(
            f'<button id="btn_{m["tab_id"]}" class="tab-btn {active_cls}" '
            f'onclick="openTab(\'{m["tab_id"]}\', this)">#{idx+1} {m["ticker"]}</button>'
        )
        tab_sections.append(item["html"].replace("{DISPLAY_STYLE}", display_style))

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")

    full_html = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>港股 CCASS 外資與北水資金流向儀表板</title>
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
        .data-table th:nth-child(1), .data-table td:nth-child(1),
        .data-table th:nth-child(2), .data-table td:nth-child(2) {{ text-align: left; }}
        .data-table th {{ color: #8b949e; font-weight: 600; }}
        .clickable-row {{ cursor: pointer; transition: background 0.15s; }}
        .clickable-row:hover {{ background: rgba(88, 166, 255, 0.1); }}
        .badge {{ padding: 3px 8px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }}
        .badge-ok {{ background: rgba(38, 166, 154, 0.15); color: #80cbc4; }}
        .badge-warn {{ background: rgba(255, 167, 38, 0.2); color: #ffcc80; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 港股 CCASS 外資與北水資金流向儀表板</h1>
            <div class="meta">最後更新：{hkt_now}</div>
        </header>
        {master_table_html}
        <div id="ticker-tabs" class="tabs">{"".join(tab_buttons)}</div>
        {"".join(tab_sections)}
    </div>
    <script>
        function openTab(tabId, btn) {{
            document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            const activeEl = document.getElementById('tab_' + tabId);
            activeEl.style.display = 'block';
            btn.classList.add('active');
            activeEl.querySelectorAll('.plotly-graph-div').forEach(plot => Plotly.Plots.resize(plot));
        }}

        function jumpToTab(tabId) {{
            const btn = document.getElementById('btn_' + tabId);
            if (btn) {{
                openTab(tabId, btn);
                document.getElementById('ticker-tabs').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            }}
        }}
    </script>
</body>
</html>"""

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"✅ 已成功生成 {OUTPUT_HTML}（共 {len(items)} 隻股票完成排名）。", flush=True)

if __name__ == "__main__":
    main()
