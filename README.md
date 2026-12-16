# FastClustGDD 五資料集重現包（組員共享版）

本重現包收錄 **FastClustGDD** 的完整實驗程式、五資料集正式結果（種子 `15–19` × 5 次配對下游訓練）、圖表重繪腳本與環境鎖定檔。

## 1. 直接查閱成果

- [REPORT.md](REPORT.md)：給組員閱讀與簡報整理的完整中文成果報告（含 600 vs 300 epoch 公平收斂對照）。
- [fastgdd/report.md](fastgdd/report.md)：自動彙整的五資料集正式表格（含 95% 信賴區間、子階段耗時拆解與門檻判定）。
- [fastgdd/fig_summary.png](fastgdd/fig_summary.png)：蒸餾耗時與測試集 ACC 差值對比圖。
- [fastgdd/fig_convergence.png](fastgdd/fig_convergence.png) 與 [fastgdd/convergence_results.json](fastgdd/convergence_results.json)：0–600 epoch 驗證集收斂曲線與 300ep 公平對照結果。
- [fastgdd/results.json](fastgdd/results.json) 與 `fastgdd/logs/formal_*.jsonl`：25 個正式種子（5 資料集 × 5 種子）原始事件紀錄。

## 2. 免 GPU 重算報表與重繪圖表

只要本機已有 `Python 3.10+`（含 `numpy`、`scipy`、`torch`、`matplotlib`），不需 GPU 即可從 `fastgdd/logs/` 重新產出 `results.json`、`report.md` 與 `fig_summary.png`：

```bash
PYTHON=/path/to/python bash run.sh --recompute-only
```

（若已執行過下方 `setup-env.sh`，可省略 `PYTHON=...`，腳本會自動使用 `./.venv-cu128/bin/python`。）

## 3. 從乾淨目錄重跑實驗

### (A) 建立環境
需求：Linux、Python 3.12、NVIDIA GPU 與 CUDA 12.8 相容驅動：

```bash
bash setup-env.sh
```

### (B) 準備五份資料集
`Cora` 與 `Citeseer` 的 Planetoid 原始檔已隨包附在 `data/xxx/data/`。大型資料集（`ogbn-arxiv`、`flickr`、`reddit`）若工作站已有現成目錄，直接連結並校驗 SHA-256：

```bash
bash prepare-data.sh --link-only /path/to/ClustGDD_Course_GPU/data
```

若完全從外部機器重新下載，請執行 `bash prepare-data.sh` 查看三份大型資料集的來源與放置路徑後，再執行 `bash prepare-data.sh --check-only` 驗證 `data/datasets.sha256`。

### (C) 執行冒煙測試與正式實驗

```bash
bash run.sh --smoke-only cora     # 單資料集數值與梯度審計（建議先跑）
bash run.sh --smoke-only          # 五資料集全部審計
bash run.sh --formal              # 完整五資料集 x 5 種子（已完成種子會自動跳過，可加 --force 重跑）
bash run.sh --recompute-only      # 重算報表與圖表
```
