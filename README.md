# Piano Key & Finger Tracking｜鋼琴琴鍵與手指追蹤分析

## 簡介

此為獨立技術實作，結合鋼琴琴鍵辨識、手指位置追蹤及壓力手套感測資料處理三項技術，分析手指與鋼琴琴鍵之間的對應關係，並將分析結果以影片及結構化資料輸出。

## 核心功能

- 鋼琴琴鍵床偵測與自動座標校準
- 標準 88 鍵琴鍵位置及音名對應
- 手部與手指位置追蹤
- 手指位置與琴鍵對應分析
- 壓力手套感測資料接收與處理
- 多項辨識信心值計算
- 分析影片、CSV 與 JSON 資料輸出

## 技術特色

- 自動建立標準化琴鍵座標，減少人工校準需求。
- 結合琴鍵辨識、手指追蹤與壓力感測資料，建立多來源資訊分析流程。
- 採用模組化程式架構，便於功能維護及後續擴充。

## 安裝

```powershell
python -m pip install -r requirements.txt
```

## 使用方式

一般影片只需要：

```powershell
python main.py `
  --video .\input\piano_movie.mp4 `
  --analyze-every 30 `
  --no-display
```

不需要輸入其他琴鍵校準參數。所有預設值均集中在 `config/settings.py`。

影片開頭請保留約 30 幀完整、無手遮擋的鋼琴畫面。程式會自動：

1. 找出琴鍵床外框，排除琴身、前緣及背景。
2. 將畫面轉成標準化琴鍵座標。
3. 以標準鋼琴幾何建立 52 個等寬白鍵。
4. 將 36 個黑鍵固定在正確的白鍵交界。
5. 鎖定 A0～C8，後續不再重新校準琴鍵。
6. 每幀追蹤手指，每 30 幀分析一次手指所在音名。

這裡的「自動校準」會適應不同影片中琴鍵床的位置與大小，但不會依反光或局部縫線
逐鍵調整，因此換影片時不需要人工測試參數。

## 壓力模式

```powershell
python main.py `
  --video .\input\piano_movie.mp4 `
  --analyze-every 30 `
  --pressure `
  --no-display
```

壓力門檻、基準樣本數和 UDP 設定同樣位於 `config/settings.py`。

## 輸出

- `output/recognition.mp4`
- `output/recognition.csv`
- `output/recognition.json`

分析結束後終端機會顯示：

```text
分析完成
有效音名辨識筆數：150
平均手部信心值：0.980
平均琴鍵信心值：1.000
平均位置信心值：0.860
整體信心值（幾何平均）：0.911 (91.1%)
```

每筆音名的綜合信心值使用手部、琴鍵、位置三項信心值的幾何平均，不會修改或隱藏
任何分項數據，也不會用固定加分把結果強制提高。

## 主要結構

```text
piano_system/
├─ main.py
├─ config/settings.py
├─ modules/finger_tracking.py
├─ modules/finger_pressure.py
├─ modules/pressure_receiver.py
├─ modules/piano_detection/camera_recognition.py
├─ input/
└─ output/
```
