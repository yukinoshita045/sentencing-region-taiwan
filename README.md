# 地區性對刑期的影響：來自台灣刑事法院的實證研究
*Sentencing Across Regions: Evidence from Taiwan's Criminal Courts*

> 跨領域統計數據分析入門 期末報告

---

## 研究問題

1. 2021 年量刑變化是易科罰金政策（H1）還是 COVID-19 衝擊（H2）？
2. 台灣各地區法院量刑是否有系統性差異？差異有多大？
3. 罪名異質性：地區差異是否由犯罪嚴重程度驅動？
4. 機制：法官學校背景是否能解釋地區量刑差異？

---

## 主要發現

| RQ | 結論 |
|----|------|
| 政策 vs COVID | LPM DID `+0.098***`：可易科組「判≤6月」機率 2021 後持續升，偏向長期政策效果 |
| 地區差異 | 存在但有限：地區間只佔法院變異的 **9.2%**，真正單位是個別法院文化 |
| 罪名異質性 | Spearman ρ = −0.071：裁量空間與離散度無系統關係 |
| 學校機制 | 法官學校效應整體不顯著，地區係數變化 <5% |

---

## 資料來源

- **2011–2020、2023**：xlsx（司法院公開資料）
- **2021、2022、2024**：`case_laws.db`（SQLite，民國 110/111/113）
- **法官學歷**：`法官 律師 教授 名錄_新.csv`（981 位）
- 大型資料檔（`data/main.csv`、`data/main_full.csv`、`case_laws.db`）因超過 GitHub 限制未納入版控

**地區分組（6組）：**
六都（基準）、北部非六都、中部非六都、南部非六都、東部、離島

---

## 專案結構

```
.
├── src/
│   ├── build_full_dataset.py   ← 從 xlsx + DB 建立 main_full.csv
│   ├── shared.py               ← 共用函數（載入、地區分類、程序案過濾）
│   ├── main_analysis_trial.py  ← 主分析（M1–M6），輸出 output_trial/
│   ├── final_figures.py        ← 投影片用圖（x_*.png）
│   ├── judge_school.py         ← 法官學校比對
│   ├── db_loader.py            ← SQLite 資料載入
│   └── preprocessing/
│       └── sentence_parser.py  ← 刑期字串解析
├── output_trial/
│   ├── figures/                ← 所有最終圖表
│   └── tables/                 ← 迴歸結果 CSV/JSON
├── slide_final.tex             ← Beamer 投影片（xelatex 編譯）
├── slide_final.pdf             ← 編譯後 PDF
└── data/
    └── law_tables/             ← 各罪名法條對照表
```

---

## 執行方式

```bash
# 1. 建立完整資料集（需有 case_laws.db）
python -m src.build_full_dataset

# 2. 執行主分析、產生所有圖表
python -m src.main_analysis_trial
python -m src.final_figures

# 3. 編譯投影片
xelatex slide_final.tex
```

> 需要 Python 3.10+、pandas、numpy、statsmodels、matplotlib、scipy

---

## 如何執行

```bash
# 1. 建立虛擬環境（若無）
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy statsmodels matplotlib

# 2. 執行全部分析（主腳本）
python -m src.main_regression

# 3. 編譯投影片
xelatex slide_final.tex
```

---

## 模型說明

### M1 — Pooled Baseline（基準迴歸）

```
log(sentence_months) ~ region + C(crime) + C(year)
```

**目的**：在控制「犯罪類型固定效應」和「年份趨勢」後，純粹估計法院地區對量刑的效果。

**為什麼控制犯罪類型？** 不同地區受理的犯罪組成本來就不同（如離島毒品案多），若不控制，地區效應會被污染。

**叢集標準誤（cluster SE by court）**：同一法院的案件可能有相關性（相同法官文化），傳統 SE 會低估。

**結果（N=199,936, R²=0.297）：**
| 地區 | 係數 | 顯著性 | 解讀 |
|------|------|--------|------|
| 六都（基準） | 0.000 | — | — |
| 北部非六都 | −0.064 | *** | 比六都短約 6.2% |
| 中部非六都 | +0.010 | ns | 無顯著差異 |
| 南部非六都 | +0.067 | ** | 比六都長約 6.9% |
| 東部 | −0.029 | * | 比六都短約 2.8% |
| 離島 | +0.057 | ns | 樣本少，不顯著 |

---

### M2 — By-Crime Heatmap（分罪名地區效應）

```
log(sent) ~ region + C(year)  ← 分各罪名分別估計
```

**目的**：M1 的整體地區效應可能掩蓋了「特定罪名的地區異質性」。分罪名估計，能看到哪些犯罪類型有最強的地區差異。

**輸出**：`output/figures/fig_m2_heatmap.png`（橘=偏重，藍=偏輕）

---

### M3 — DID（Difference-in-Differences）

```
log(sent) ~ eligible + eligible×post2021 + region + C(crime) + C(year)
```

**目的**：2021 年刑事訴訟法修正擴大易科罰金範圍，刑期明顯下降。
這是「政策效果」還是「整體趨勢」？DID 設計分離兩者。

**Treatment 組**：可易科罰金案件（輕罪，eligibility 由法條外生決定）
**Control 組**：不可易科罰金案件（重罪）

**核心假設（平行趨勢）**：兩組在 2021 前應有相似趨勢——若重罪刑期在 2021 前也有下降，平行趨勢假設不成立。

**結果（N=187,871, R²=0.349）：**
- `eligible × post2021` = −0.401*** → 可易科案件在 2021 後額外縮短 **33%**
- 95% CI：[−0.466, −0.336]

---

### M4 — Extended Controls（加案件複雜度控制）

```
log(sent) ~ region + C(crime) + C(year) + def_count + panel_dummy
```

**目的**：M1 未控制「案件複雜度」——複雜案件（多被告、合議庭）刑期本來就不同，而各地區案件組成也不同（如六都有更多複雜的組織犯罪）。加入這些控制後，地區效應是 artifact 還是真實的？

- `def_count`：被告人數（越多越複雜）
- `panel_dummy`：合議庭（1）vs 獨任法官（0）

**結果（N=199,936, R²=0.396）：**
加控制後地區效應**持續存在**（部分顯著性上升），說明地區差異並非案件組成 artifact。

---

### M5 — School Dummy（法官學校效應）

```
log(sent) ~ region + C(crime) + C(year) + def_count + panel_dummy
           + any_ntu + any_nccu + any_soochow
```
*（僅限 school_match=1 的子樣本，N=59,104）*

**目的**：假說——「台大/政大法官判比較重（或輕）？」
加入三間法學院的 dummy 變數，估計法官母校的淨效果。

**注意限制**：school_match 樣本只有 29.6%，代表只有「有念碩士且姓名能比對到」的法官，可能有選擇偏誤。

**結果（N=59,104, R²=0.397）：**
- `any_ntu` = +0.059*（台大法官判略重）
- `any_nccu` = +0.058*（政大法官判略重）
- 效果大小很小，且地區係數變化甚微

---

### M6 — Mediation Test（學校中介地區效應？）

```
比較：
  M4_school: region 係數（無學校 dummy，school_match 子樣本）
  M5:        region 係數（有學校 dummy，同樣本）
```

**目的**：地區效應是因為「各地法院法官學校組成不同」所造成的嗎？
如果加入學校 dummy 後地區係數大幅縮小 → 學校**中介**了地區效應。
如果係數幾乎不變 → 地區差異是**獨立的**（學校不是機制）。

**結果：** 加入學校 dummy 後，各地區係數變化不超過 12%（多數 < 3%）。

**結論：法官學校背景並不能解釋地區量刑差異。**

---

## 主要輸出

### 圖表（`output/figures/`）
| 檔名 | 內容 |
|------|------|
| `fig_m1_forest.png` | M1 地區效應 forest plot |
| `fig_m2_heatmap.png` | M2 分罪名地區效應 heatmap |
| `fig_m3_did.png` | M3 DID 趨勢圖 + 係數圖 |
| `fig_m6_mediation.png` | M6 學校中介檢驗（M4 vs M5 係數對比） |
| `yearly_trend_by_eligible.png` | 輕/重罪各年刑期趨勢 |
| `reg_m1_coef_plot.png` | M1 係數圖（slide 用） |
| `judge_school_by_region.png` | 各地區法官學校組成 |

### 表格（`output/tables/`）
| 檔名 | 內容 |
|------|------|
| `reg_summary.csv` | M1/M4/M4s/M5 地區係數彙整 |
| `reg_results.json` | 所有模型完整數字（JSON） |
| `event_study_coefs.csv` | Event study 係數序列 |
| `judge_school_by_region.csv` | 各地區法官學校比例 |

---

## 主要發現

1. **地區效應真實存在**：在控制犯罪類型、年份、案件複雜度後，北部非六都比六都輕約 6.4%（p<0.001），南部非六都重約 6.7%（p<0.01）。

2. **2021 政策是主要斷點**：DID 顯示可易科案件在 2021 後額外縮短 33%（p<0.001），確認刑期下降主要由政策驅動。

3. **學校假說不成立**：法官學歷（台大/政大/東吳）對刑期影響微弱（+5~6%，p<0.10），且加入學校 dummy 後地區效應幾乎不變（< 3% 變化），地區差異並非學校中介。

4. **真正的地區效應**：可能反映法院文化、檢察起訴慣例、當地社會規範的差異，非法官個人特徵所能解釋。

---

## 技術環境

- Python 3.13
- pandas, numpy, statsmodels, matplotlib
- LaTeX（XeLaTeX + Beamer），中文字型：Heiti TC
