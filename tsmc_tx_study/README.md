# 台積電期貨（CDF）與台指期（TX）的價差

作品集第 8 頁。`spread.py` 用 beta 避險後的殘差判斷價差偏離，規則見 `研究設計_價差.md`。

`study.py` 提供資料讀取、近月合約與 beta 估計。其中也保留先前「每天固定方向做多 CDF、放空 TX」的檢驗；作品集已改用價差研究，不再採用那組結果。

## 執行

資料已附在 `data/`，執行時不需要網路或 API 金鑰。

```bash
python spread.py
```

## 輸出

- `output/spread_summary.csv`：樣本內、樣本外、全期，以及門檻 1.5 與 2.5 的穩健性
- `output/spread_yearly.csv`：逐年統計
- `output/spread_trades.csv`：各筆交易
- `output/spread_daily.csv`：每日價差、z 分數與報酬
- `output/spread_info.json`：相關、平均 beta、半衰期與是否通過事先門檻

t 值使用一般標準誤。報酬以台積電期貨名目金額為分母，未處理整數口數與保證金。
