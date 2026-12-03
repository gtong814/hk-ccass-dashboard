import os
import sys
import time
import threading
import requests
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from bs4 import BeautifulSoup
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

# 開啟即時日誌輸出，在 GitHub Actions 畫面可即時看到進度，不再一片空白
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# ==========================================
# 0. 核心設定區
# ==========================================
TEST_LIMIT = None       # None = 跑齊全部港股通
LOOKBACK_DAYS = 6       # 首次建庫設 6 日即可算出「5日淨變動」；全數建完後可改為 20 日
TOP_N_CHARTS = 20       # 只為外資買入最多的前 20 名繪製 K 線圖（保持網頁秒開）
MAX_WORKERS = 5         # 5 線程並行，速度與防封鎖最平衡
MAX_RUN_MINUTES = 25    # 每次最多跑 25 分鐘即安全存檔並更新網頁，絕不逾時白跑

DATA_DIR = "data"
OUTPUT_HTML = "index.html"
START_TIME = time.time()
THREAD_LOCAL = threading.local()

PARTICIPANT_CATEGORIES = {
    # 外資長線託管行
    "C00019": "外資託管行",  # 滙豐銀行 (HSBC)
    "C00010": "外資託管行",  # 花旗銀行 (Citibank)
    "C00039": "外資託管行",  # 渣打銀行
    "C00100": "外資託管行",  # 摩根大通銀行
    "C00074": "外資託管行",  # 德意志銀行
    # 外資投行
    "B01451": "外資投行",    # 高盛
    "B01274": "外資投行",    # 摩根士丹利
    "B01161": "外資投行",    # 瑞銀
    "B01224": "外資投行",    # 美林
    "B01345": "外資投行",    # 巴克萊
    "B01508": "外資投行",    # 摩根大通證券
    # 北水 (港股通)
    "A00003": "北水(港股通)", # 滬港通
    "A00004": "北水(港股通)", # 深港通
}

def classify_participant(pid: str) -> str:
    return PARTICIPANT_CATEGORIES.get(pid, "其他券商/散戶")

def is_time_up() -> bool:
    return (time.time() - START_TIME) > (MAX_RUN_MINUTES * 60)

# ==========================================
# 1. 直接從港交所取得最新「南向港股通」名單（只抓港股，排除 A 股）
# ==========================================
def get_ggt_watchlist() -> dict[str, str]:
    watchlist = {}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    # t=hk 已完整包含滬+深南向港股通；t=sz 是深圳 A 股 (7xxxx)，不應抓取
    url = "https://www3.hkexnews.hk/sdw/search/mutualmarket_c.aspx?t=hk"
    try:
        resp = requests.get(url, headers=headers, timeout=(10, 20))
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.find("table", id="mutualmarket-result")
        if table and table.find("tbody"):
            for tr in table.find("tbody").find_all("tr"):
                code_td = tr.find("td", class_="col-stock-code")
                name_td = tr.find("td", class_="col-stock-name")
                if not (code_td and name_td):
                    continue
                code_div = code_td.find("div", class_="mobile-list-body")
                name_div = name_td.find("div", class_="mobile-list-body")
                code_raw = code_div.get_text(strip=True) if code_div else code_td.get_text(strip=True)
                name = name_div.get_text(strip=True) if name_div else name_td.get_text(strip=True)
                if not code_raw.isdigit():
                    continue
                code_int = int(code_raw)
                # 只保留正常港股 (0001~9999)，排除 7xxxx 深圳A股、8xxxx 人民幣櫃台、9xxxx 上海A股
                if not (1 <= code_int <= 9999):
                    continue
                yf_code = f"{str(code_int).zfill(4)}.HK"
                watchlist[yf_code] = name
    except Exception as e:
        print(f"⚠️ 讀取港交所港股通名單失敗: {e}", flush=True)

    print(f"✅ 成功從港交所載入最新港股通名單，共 {len(watchlist)} 隻港股。", flush=True)
    return watchlist

# ==========================================
# 2. 分批安全下載全部股價（每批 50 隻，防 Yahoo 卡死）
# ==========================================
def batch_load_hk_prices(tickers: list[str], days: int, chunk_size: int = 50) -> dict[str, pd.DataFrame]:
    end_dt = pd.Timestamp.today().normalize()
    start_dt = end_dt - pd.Timedelta(days=int(days * 1.8) + 25)
    price_map = {}
    total = len(tickers)
    print(f"📥 開始分批下載 {total} 隻港股股價（每批 {chunk_size} 隻）...", flush=True)

    for i in range(0, total, chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            raw = yf.download(
                chunk,
                start=start_dt.strftime("%Y-%m-%d"),
                end=(end_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
                timeout=15,
            )
            if raw.empty:
                continue

            for t in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if t not in raw.columns.get_level_values(0):
                            continue
                        df_t = raw[t].copy()
                    else:
                        if len(chunk) == 1 and chunk[0] == t:
                            df_t = raw.copy()
                        else:
                            continue
                    df_t.index = pd.to_datetime(df_t.index).tz_localize(None).normalize()
                    df_t.index.name = "date"
                    df_t = df_t[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    if len(df_t) >= 2:
                        price_map[t] = df_t
                except Exception:
                    continue
        except Exception as e:
            print(f"⚠️ 第 {i+1}~{min(i+chunk_size, total)} 批股價下載出現異常：{e}", flush=True)

        print(f"   股價下載進度：{min(i + chunk_size, total)}/{total}（有效 {len(price_map)} 隻）", flush=True)

    print(f"✅ 股價下載完成，共取得 {len(price_map)} 隻有效數據。", flush=True)
    return price_map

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
# 3. 高速複用 Session 港交所爬蟲 + CSV 快取
# ==========================================
def get_hkex_session(force_refresh: bool = False):
    url = "https://www3.hkexnews.hk/sdw/search/searchsdw_c.aspx"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": url,
    }
    count = getattr(THREAD_LOCAL, "req_count", 0)
    if force_refresh or not hasattr(THREAD_LOCAL, "session") or count >= 40:
        session = requests.Session()
        resp = session.get(url, headers=headers, timeout=(10, 15))
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        vs = soup.find("input", {"id": "__VIEWSTATE"})
        vsg = soup.find("input", {"id": "__VIEWSTATEGENERATOR"})
        THREAD_LOCAL.session = session
        THREAD_LOCAL.headers = headers
        THREAD_LOCAL.viewstate = vs["value"] if vs else ""
        THREAD_LOCAL.viewstate_gen = vsg["value"] if vsg else ""
        THREAD_LOCAL.req_count = 0

    THREAD_LOCAL.req_count += 1
    return THREAD_LOCAL.session, THREAD_LOCAL.headers, THREAD_LOCAL.viewstate, THREAD_LOCAL.viewstate_gen

def fetch_hkex_ccass_single_day(stock_code: str, target_date: pd.Timestamp) -> pd.DataFrame:
    url = "https://www3.hkexnews.hk/sdw/search/searchsdw_c.aspx"
    code_5d = str(stock_code).replace(".HK", "").strip().zfill(5)
    date_slash = target_date.strftime("%Y/%m/%d")
    today_str = datetime.now().strftime("%Y%m%d")

    for attempt in range(2):
        try:
            session, headers, vs, vsg = get_hkex_session(force_refresh=(attempt == 1))
            if not vs:
                continue
            payload = {
                "__EVENTTARGET": "btnSearch",
                "__EVENTARGUMENT": "",
                "__VIEWSTATE": vs,
                "__VIEWSTATEGENERATOR": vsg,
                "today": today_str,
                "sortBy": "shareholding",
                "sortDirection": "desc",
                "txtShareholdingDate": date_slash,
                "txtStockCode": code_5d,
                "txtStockName": "",
                "txtParticipantID": "",
                "txtParticipantName": "",
                "btnSearch": "搜尋",
            }
            resp_post = session.post(url, data=payload, headers=headers, timeout=(10, 15))
            resp_post.raise_for_status()
            soup = BeautifulSoup(resp_post.text, "html.parser")

            if soup.find("div", class_="search-no-result"):
                return pd.DataFrame()

            table = soup.find("table", class_="table-scroll")
            if not table or not table.find("tbody"):
                continue

            total_issued = None
            summary_panel = soup.find("div", id="pnlResultSummary")
            if summary_panel:
                for row in summary_panel.find_all("div", class_="ccass-search-datarow"):
                    label = row.get_text(" ", strip=True)
                    if "已發行股份" in label or "Issued Shares" in label:
                        val_div = row.find("div", class_="value")
                        if val_div:
                            total_issued = int(val_div.get_text(strip=True).replace(",", ""))
                            break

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
        except Exception:
            time.sleep(0.4)
    return pd.DataFrame()

def load_or_update_ccass_cache(ticker: str, target_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, bool]:
    """回傳 (ccass_df, is_complete)"""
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
    hit_timeout = False
    for d in target_dates:
        d_str = d.strftime("%Y-%m-%d")
        if d_str not in existing_dates:
            if is_time_up():
                hit_timeout = True
                break
            df_day = fetch_hkex_ccass_single_day(ticker, d)
            if not df_day.empty:
                new_dfs.append(df_day)
            time.sleep(0.25)

    if new_dfs:
        combined = pd.concat([cached_df] + new_dfs, ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "participant_id"])
        combined.to_csv(cache_path, index=False)
    else:
        combined = cached_df

    if combined.empty:
        return combined, (not hit_timeout)

    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    min_date = target_dates.min()
    return combined[combined["date"] >= min_date].copy(), (not hit_timeout)

# ==========================================
# 4. 單一股票指標計算與圖表生成
# ==========================================
def process_single_stock(ticker: str, name: str, price_df: pd.DataFrame, lookback_days: int) -> tuple[dict | None, bool]:
    try:
        recent_days = price_df.index[-lookback_days:]
        ccass_df, is_complete = load_or_update_ccass_cache(ticker, recent_days)
        if ccass_df.empty:
            return None, is_complete

        ccass_df["category"] = ccass_df["participant_id"].apply(classify_participant)
        pivot_shares = ccass_df.pivot_table(
            index="date", columns="category", values="shares", aggfunc="sum", fill_value=0
        ).sort_index()
        if len(pivot_shares) < 2:
            return None, is_complete

        pivot_shares["CCASS總持股"] = pivot_shares.sum(axis=1)
        latest_issued = ccass_df.sort_values("date")["total_issued"].iloc[-1]
        diff_5d = pivot_shares.diff(min(5, len(pivot_shares) - 1)).iloc[-1]
        ccass_daily_chg_pct = (pivot_shares["CCASS總持股"].diff(1).iloc[-1] / latest_issued) * 100

        latest_close = price_df["Close"].iloc[-1]
        prev_close = price_df["Close"].iloc[-2]
        price_chg_pct = ((latest_close - prev_close) / prev_close) * 100

        return {
            "price_df": price_df,
            "pivot_shares": pivot_shares,
            "latest_issued": latest_issued,
            "metrics": {
                "ticker": ticker,
                "name": name,
                "tab_id": ticker.replace(".", "_"),
                "close": latest_close,
                "price_chg_pct": price_chg_pct,
                "fc_5d_m": diff_5d.get("外資託管行", 0) / 1e6,
                "fc_5d_pct": (diff_5d.get("外資託管行", 0) / latest_issued) * 100,
                "ib_5d_pct": (diff_5d.get("外資投行", 0) / latest_issued) * 100,
                "sb_5d_pct": (diff_5d.get("北水(港股通)", 0) / latest_issued) * 100,
                "is_abnormal": abs(ccass_daily_chg_pct) > 1.0,
                "ccass_daily_chg_pct": ccass_daily_chg_pct,
            }
        }, is_complete
    except Exception:
        return None, True

def build_ticker_chart_html(item: dict, is_active: bool) -> str:
    m = item["metrics"]
    pivot_shares = item["pivot_shares"]
    price_df = item["price_df"]
    latest_issued = item["latest_issued"]

    diff_5d = pivot_shares.diff(min(5, len(pivot_shares) - 1)).iloc[-1]
    diff_total = pivot_shares.iloc[-1] - pivot_shares.iloc[0]
    latest_settle = pivot_shares.index[-1].strftime("%Y-%m-%d")

    if m["is_abnormal"]:
        alert_html = f'<div class="alert alert-warn">⚠️ <strong>異常籌碼預警：</strong>最新結算日 ({latest_settle}) CCASS 總持股單日變動 <strong>{m["ccass_daily_chg_pct"]:+.2f}%</strong>，可能涉及 ADS 轉倉、配股或大股東存倉。</div>'
    else:
        alert_html = f'<div class="alert alert-ok">✅ <strong>籌碼狀態正常：</strong>最新結算日 ({latest_settle}) CCASS 總持股單日變動 <strong>{m["ccass_daily_chg_pct"]:+.2f}%</strong>，無明顯跨市場轉倉異動。</div>'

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
        height=520, margin=dict(l=40, r=40, t=40, b=40),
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
        "區間累計淨增減 (百萬股)": diff_total / 1e6,
        "區間佔比變動 (%)": (diff_total / latest_issued) * 100,
    })
    order = ["外資託管行", "外資投行", "北水(港股通)", "其他券商/散戶", "CCASS總持股"]
    summary_df = summary_df.reindex([c for c in order if c in summary_df.index]).round(2)
    table_html = summary_df.to_html(classes="data-table", border=0)

    def fmt_kpi(cat):
        val = diff_5d.get(cat, 0) / 1e6
        pct = (diff_5d.get(cat, 0) / latest_issued) * 100
        cls = "pos" if val >= 0 else "neg"
        return f'<div class="kpi-val {cls}">{val:+.2f} M 股</div><div class="kpi-sub">{pct:+.3f}% 總股本</div>'

    price_cls = "pos" if m["price_chg_pct"] >= 0 else "neg"
    display_style = "block" if is_active else "none"

    return f"""
    <div id="tab_{m['tab_id']}" class="tab-content" style="display: {display_style};">
        {alert_html}
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-title">外資託管行 (5日淨變動)</div>{fmt_kpi("外資託管行")}</div>
            <div class="kpi-card"><div class="kpi-title">外資投行 (5日淨變動)</div>{fmt_kpi("外資投行")}</div>
            <div class="kpi-card"><div class="kpi-title">北水 港股通 (5日淨變動)</div>{fmt_kpi("北水(港股通)")}</div>
            <div class="kpi-card">
                <div class="kpi-title">{m['ticker']} {m['name']} 最新收市價</div>
                <div class="kpi-val {price_cls}">HK$ {m['close']:.2f}</div>
                <div class="kpi-sub {price_cls}">{m['price_chg_pct']:+.2f}%</div>
            </div>
        </div>
        <div class="panel">{chart_html}</div>
        <div class="panel">
            <h3 style="margin-top:0;">📋 各類資金持股與變動明細</h3>
            {table_html}
        </div>
    </div>
    """

def build_master_summary_table(ranked_items: list[dict], top_n: int) -> str:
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
        has_chart = rank <= top_n
        row_cls = "clickable-row" if has_chart else ""
        click_attr = f'onclick="jumpToTab(\'{m["tab_id"]}\')"' if has_chart else ""
        chart_tag = '<span class="chart-tag">📈 圖表</span>' if has_chart else ""

        rows_html.append(f"""
        <tr class="{row_cls}" {click_attr}>
            <td>#{rank}</td>
            <td><strong>{m['ticker']}</strong> {m['name']} {chart_tag}</td>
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
            <h3 style="margin:0;">🏆 港股通總覽排名 — 按外資託管行 5 日淨增持 (% 總股本)</h3>
            <input type="text" id="searchInput" onkeyup="filterTable()" placeholder="🔍 搜尋代號或名稱（如 0700、騰訊）..."
                   style="width:100%; max-width:300px; padding:8px 12px; border-radius:6px; border:1px solid #30363d; background:#0d1117; color:#e6edf3;">
        </div>
        <div style="max-height: 460px; overflow-y: auto;">
            <table class="data-table master-table">
                <thead>
                    <tr>
                        <th>排名</th>
                        <th>股份</th>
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
        </div>
    </div>"""

# ==========================================
# 5. 主流程 -> 輸出 index.html
# ==========================================
def main():
    ggt_dict = get_ggt_watchlist()
    items_to_run = list(ggt_dict.items())
    if TEST_LIMIT:
        items_to_run = items_to_run[:TEST_LIMIT]

    # 1. 分批下載全部股價
    price_map = batch_load_hk_prices([t for t, _ in items_to_run], LOOKBACK_DAYS)

    # 2. 多線程高速抓取 CCASS（帶 25 分鐘安全存檔上限）
    results = []
    unfinished_count = 0
    valid_tasks = [(t, n, price_map[t]) for t, n in items_to_run if t in price_map]
    print(f"🚀 開始處理 {len(valid_tasks)} 隻股份 CCASS（安全上限 {MAX_RUN_MINUTES} 分鐘）...", flush=True)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_single_stock, t, n, p_df, LOOKBACK_DAYS): t
            for t, n, p_df in valid_tasks
        }
        for idx, future in enumerate(as_completed(futures), start=1):
            res, is_complete = future.result()
            if res:
                results.append(res)
            if not is_complete:
                unfinished_count += 1
            if idx % 25 == 0 or idx == len(valid_tasks):
                elapsed = (time.time() - START_TIME) / 60
                print(
                    f"📊 進度：{idx}/{len(valid_tasks)} | 已建庫有效：{len(results)} 隻 | 待下輪補齊：{unfinished_count} 隻 | 已耗時：{elapsed:.1f} 分鐘",
                    flush=True,
                )

    if not results:
        print("❌ 沒有可用的股票數據。", flush=True)
        return

    results.sort(key=lambda x: x["metrics"]["fc_5d_pct"], reverse=True)

    master_table_html = build_master_summary_table(results, TOP_N_CHARTS)
    top_items = results[:TOP_N_CHARTS]
    tab_buttons = []
    tab_sections = []

    for idx, item in enumerate(top_items):
        is_active = idx == 0
        m = item["metrics"]
        active_cls = "active" if is_active else ""
        tab_buttons.append(
            f'<button id="btn_{m["tab_id"]}" class="tab-btn {active_cls}" '
            f'onclick="openTab(\'{m["tab_id"]}\', this)">#{idx+1} {m["ticker"]} {m["name"]}</button>'
        )
        tab_sections.append(build_ticker_chart_html(item, is_active))

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")

    full_html = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>港股通 CCASS 外資與北水資金流向儀表板</title>
    <script src="https://cdn.jsdelivr.net/npm/plotly.js-dist@4.3.1/plotly.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }}
        .container {{ max-width: 1280px; margin: 0 auto; }}
        header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 16px; border-bottom: 1px solid #30363d; padding-bottom: 12px; flex-wrap: wrap; gap: 8px; }}
        h1 {{ margin: 0; font-size: 1.45rem; }}
        .meta {{ color: #8b949e; font-size: 0.88rem; }}
        .tabs {{ display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }}
        .tab-btn {{ background: #161b22; color: #8b949e; border: 1px solid #30363d; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; transition: 0.15s; }}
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
        .data-table th {{ color: #8b949e; font-weight: 600; position: sticky; top: 0; background: #161b22; }}
        .clickable-row {{ cursor: pointer; transition: background 0.15s; }}
        .clickable-row:hover {{ background: rgba(88, 166, 255, 0.12); }}
        .badge {{ padding: 3px 8px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }}
        .badge-ok {{ background: rgba(38, 166, 154, 0.15); color: #80cbc4; }}
        .badge-warn {{ background: rgba(255, 167, 38, 0.2); color: #ffcc80; }}
        .chart-tag {{ background: rgba(31, 111, 235, 0.25); color: #58a6ff; font-size: 0.75rem; padding: 2px 6px; border-radius: 4px; margin-left: 6px; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 港股通 CCASS 外資與北水資金流向儀表板（共掃描 {len(results)} 隻）</h1>
            <div class="meta">最後更新：{hkt_now}</div>
        </header>
        {master_table_html}
        <h3 style="margin-bottom:12px;">📈 外資買入 Top {len(top_items)} 個股詳細走勢</h3>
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

        function filterTable() {{
            const q = document.getElementById("searchInput").value.toUpperCase();
            document.querySelectorAll(".master-table tbody tr").forEach(tr => {{
                tr.style.display = tr.innerText.toUpperCase().includes(q) ? "" : "none";
            }});
        }}
    </script>
</body>
</html>"""

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(full_html)

    if unfinished_count > 0:
        print(f"⏳ 本輪已安全存檔 {len(results)} 隻並更新網頁！尚餘 {unfinished_count} 隻，請再按一次 Run workflow 繼續接力。", flush=True)
    else:
        print(f"🎉 全數港股通建庫完成！共 {len(results)} 隻股份已寫入 {OUTPUT_HTML}。", flush=True)

if __name__ == "__main__":
    main()
