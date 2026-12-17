# FastClustGDD 五資料集重現包（完整更新版）

本重現包收錄 **FastClustGDD** 的完整實驗程式、五資料集正式結果（含 **Original ClustGDD 原論文基準**、**CAAR-B 優化基線**、**Stage 1 / 2 / 3**）、600 vs 300 epoch 收斂對照、31 頁 v2 簡報及環境鎖定檔。

## 1. 直接查閱成果

[簡報導讀與專有名詞解析](簡報導讀與專有名詞解析.md) 對應 24 頁主簡報與 7 頁附錄。第 29、30 頁是五資料集主表，第 31 頁是 ogbn-products 封存計時。

**重現範圍**　正式日誌涵蓋五組方法共 625 筆下游結果。Original 另存 25 筆資料集與種子摘要，未附逐次 GCN 紀錄。可重算其種子平均的跨種子彙整，無法從封存摘要逐筆核對全部 125 次下游評估。新版 eval_original.py 會另存 runs 明細。

- [FastClustGDD_Group2_v2.pptx](FastClustGDD_Group2_v2.pptx)：視覺化改版之 31 頁正式簡報，含 24 頁主簡報與 7 頁附錄／Backup（基於 `archive/FastClustGDD_Group2_revised.pptx` 與原始母版 `slides_template/FastClustGDD_Group2_orig.pptx` 重建；簡報命名對應：`ClustGDD-Bal` = 報告/日誌之 `CAAR-B`、`+ PA-FTR` = `Stage 1`、`FastClustGDD` = `Stage 2`）。舊版簡報已封存於 `archive/FastClustGDD_Group2_revised.pptx`。
- [書面報告.md](書面報告.md)：小組書面報告，包含方法、Machine A 探索實驗、正式比較與研究限制。
- [REPORT.md](REPORT.md)：組內成果報告（含瓶頸拆解、PA-FTR / Ridge-SVD / Sinkhorn-OT 設計與 600 vs 300 epoch 對照）。
- [fastgdd/report.md](fastgdd/report.md)：自動彙整的五資料集正式表格（含 95% 信賴區間、子階段耗時拆解與門檻判定）。
- [fastgdd/fig_summary.png](fastgdd/fig_summary.png) 與 [fastgdd/fig_convergence.png](fastgdd/fig_convergence.png)：蒸餾耗時、ACC 差值與 0–600 epoch 收斂曲線圖表。
- [fastgdd/original_results.json](fastgdd/original_results.json)、[fastgdd/results.json](fastgdd/results.json)、[fastgdd/convergence_results.json](fastgdd/convergence_results.json) 與 `fastgdd/logs/formal_*.jsonl`：完整 JSON 彙整與 25 個正式種子原始事件紀錄。

## 2. 免 GPU 重算報表與重編投影片

只要本機已有 `Python 3.10+`（含 `numpy`、`scipy`、`matplotlib`），不需 GPU 即可從 `fastgdd/logs/` 重新產出 `results.json`、`report.md` 與 `fig_summary.png`：

```bash
PYTHON=/path/to/python bash run.sh --recompute-only
```

若要從封存母版（`archive/FastClustGDD_Group2_revised.pptx`）與 JSON 數據重新產出 `FastClustGDD_Group2_v2.pptx`（需額外安裝 `python-pptx`）：

```bash
PYTHON=/path/to/python bash run.sh --slides
```

（若已執行過下方 `setup-env.sh`，可省略 `PYTHON=...`，腳本會自動使用 `./.venv-cu128/bin/python`。）

## 3. 從乾淨目錄重跑實驗

### (A) 建立環境
需求：Linux、Python 3.12、NVIDIA GPU 與 CUDA 12.8 相容驅動：

```bash
bash setup-env.sh
# 若需重編投影片，可再加裝：./.venv-cu128/bin/pip install python-pptx
```

### (B) 準備五份資料集
`Cora` 與 `Citeseer` 的 Planetoid 原始檔已隨包附在 `data/xxx/data/`。大型資料集（`ogbn-arxiv`、`flickr`、`reddit`）若工作站已有現成目錄，直接連結並校驗 SHA-256：

```bash
bash prepare-data.sh --link-only /path/to/ClustGDD_Course_GPU/data
```

若完全從外部機器重新下載，請執行 `bash prepare-data.sh` 查看三份大型資料集的來源與放置路徑後，再執行 `bash prepare-data.sh --check-only` 驗證 `data/datasets.sha256`。

可用 `bash prepare-data.sh --small-only` 檢查包內 16 個 Planetoid 檔案。載入器從專案的 `data/` 解析所有資料集路徑。大型圖需符合 manifest 的預處理格式，直接下載的原始資料未必可用。

### (C) 執行冒煙測試與各項基準實驗

隨附 25 個完成標記。要重跑全部種子，請在副本用 `bash run.sh --formal --force`。每個種子的日誌完成後才會替換舊檔。Original 的既有 JSON 只保存逐種子均值，新執行會另記各次下游結果。選用的 `--compare-identity` 會固定 Original 的合成特徵、標籤和初始化，配對測試粗化圖與單位矩陣，不會改寫正式 Original 成績。

```bash
bash run.sh --smoke-only cora     # 單資料集數值與梯度審計（建議先跑）
bash run.sh --smoke-only          # 五資料集全部審計
bash run.sh --formal              # 完整五資料集 x 5 種子（只跳過指紋相符的新紀錄，可加 --force 重跑）
bash run.sh --original            # 重跑上游蒸餾流程，共用 GCN 評估器
bash run.sh --original --compare-identity  # 額外的配對圖結構實驗，存到 fastgdd/adjacency_control.json
bash run.sh --convergence         # 重跑 600 vs 300 epoch 公平收斂曲線對照
bash run.sh --recompute-only      # 重算報表與圖表
bash run.sh --slides              # 由封存母版與 JSON 重編 31 頁 FastClustGDD_Group2_v2.pptx（需 python-pptx）
python fastgdd/eval_fc1_teachers.py  # 補充實驗：重跑五資料集 Base vs. Fast FC1 教師測試準確率
python fastgdd/eval_ogbn_products.py # 補充實驗：重跑 ogbn-products 同機擴展性壓力測試（需 ogb、pyg）
```

## 紀錄驗證與版本管理

- 封存的 25 份正式 JSONL 與設定由 fastgdd/legacy_manifest.json 核對，SHA-256 計算前統一換行。legacy 只確認檔案與本次複審時相同，無法回推原始實驗的程式版本或選參歷程。Original 有逐種子摘要，收斂實驗與 Pilot 缺少早期逐次紀錄。
- 新版 Pilot 加入 50 步，固定錨定權重 0.4，記錄 Ridge 學習率。未通過門檻或只跑部分組合時，候選設定寫入 pilot_candidate.json，程式回傳失敗並保留 locked.json。
- 新版正式實驗僅在程式、設定及紀錄指紋吻合時沿用快取。舊版 .ok 沒有指紋，首次執行 --formal 會重跑。只查看封存成績請使用 --recompute-only。更新設定後須跑完整 --formal，混合版本會中止分析。既有日誌、標記及設定更新前會備份到各自目錄的 archive/。收斂實驗保存每次訓練曲線，Original 新執行會保存各次結果。
- `--slides` 會重建 `FastClustGDD_Group2_v2.pptx`（讀取封存於 `archive/FastClustGDD_Group2_revised.pptx` 的舊版簡報；若需同時重編舊版可單獨執行 `python fastgdd/build_revised_slides.py`）。講稿和部分摘要引用本次封存結果，若重新訓練改變數據，提交前要同步核對書面報告、簡報導讀及講稿摘要。
- 可用 python fastgdd/test_provenance.py 在暫存目錄測試快取失效、Pilot 門檻及備份行為。


### 補充實驗與封存時間

[逐頁導讀](簡報導讀與專有名詞解析.md)對應 31 頁簡報。補充腳本預設另寫 `fastgdd/fc1_five_datasets_eval.json` 與 `fastgdd/ogbn_products_eval.json`。簡報使用封存的 `*_results.json`，重跑結果請另行比較。

ogbn-products 的 `v2_includes_refinement_setup` 會把兩組 PA-FTR 的 `refine_setup_s` 納入 `distill_s`，CPU 分群包含裝置間搬移。`distill_wall_s` 加總共用 GLS、共用前段與各自分支的 CUDA 同步經過時間，排除讀檔、教師測試與下游 GCN。簡報的 10.8× 沿用舊分段紀錄。ClustGDD-Bal 失敗時保留階段及錯誤訊息，區分 cpu_oom、cuda_oom、other，其他錯誤與下游失敗會重新拋出。
