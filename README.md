# 台指期相關研究程式

劉應侑｜對應《量化研究作品集》第 02、04 項。

| 資料夾 | 內容 | 作品集 |
|---|---|---|
| `tx_hedge_study/` | 台股選股組合加上台指期空單的 beta 避險回測 | 第 3–6 頁 |
| `tsmc_tx_study/` | 多台積電期貨、空台指期的盤中與隔夜相對報酬 | 第 8 頁 |

## 執行

需要 Python 3.11 以上（以 Python 3.13、pandas 3.0 測試）。資料已附在各 `data/`，執行時不需要網路或 API 金鑰。

```bash
pip install -r requirements.txt

cd tx_hedge_study
python run_study.py      # 約 1 分鐘

cd ../tsmc_tx_study
python study.py          # 數秒
```

`output/` 內已有結果，重新執行會覆寫。圖表的中文字型依序嘗試 Microsoft JhengHei、PingFang TC、Noto Sans CJK TC。

## 資料來源

- 期貨日行情、個股價量、月營收、除權息：FinMind。
- 比賽期間的淨值與持股：玉山 AI CUP 2026 主辦單位每日提供的模擬帳戶資料。
- 比賽期間的收盤價：臺灣證券交易所、證券櫃檯買賣中心。

程式開發過程使用 AI 工具協助。內容僅供研究說明，不構成投資建議。
