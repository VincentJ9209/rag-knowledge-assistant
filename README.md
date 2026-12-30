# RAG Assistant｜知識檢索助手

針對固定的 FAQ 知識庫回答問題並附上來源，同時用同一組題目比較不同檢索方式。

適合想了解如何評估 RAG、再決定檢索方案的人。以 DataTalks.Club 的 139 筆 LLM Zoomcamp FAQ 為語料，可用 OpenAI，也可用 Ollama 在本機執行。沒有雲端部署。

[評估結果](#評估結果) ・ [快速開始](#快速開始) ・ [系統架構](#系統架構) ・ [設計取捨](#設計取捨) ・ [限制](#限制)

## 核心能力

- **兩種檢索**：SQLite 全文檢索，以及 OpenAI Embeddings 搭配 NumPy 的向量檢索。
- **固定評估流程**：語料、695 題測試題與切分方式都有版本紀錄，可重跑比較。
- **問答 API**：FastAPI 提供 `POST /ask`，回傳答案、檢索方式與來源。
- **本機問答**：透過 Ollama 執行，不需要 API key，也不會改送雲端。
- **引用檢查**：本機模式只接受確實送進模型的文件編號，缺少有效引用時回傳 `UNKNOWN`。

## 評估結果

486 題用來調整參數，209 題保留到最後才比較。測試日期為 2026-08-13，每題取前 5 筆結果。

| 檢索方式 | Hit Rate@5 | MRR |
|---|---:|---:|
| 關鍵字 | 0.9713 | 0.8561 |
| 向量 `text-embedding-3-small` | **0.9809** | **0.9120** |

向量檢索多找到 2 題的正確來源，排名也較前面，但需要 API 費用。關鍵字檢索能完全在本機執行，因此保留為預設。原始結果在 [`data/evaluation/`](data/evaluation/)。

## 快速開始

需要 Python 3.14 與 uv。使用 OpenAI 時，複製 `.env.example` 為 `.env` 並填入 `OPENAI_API_KEY`。

```bash
# 安裝
uv sync --frozen --dev

# 啟動
uv run uvicorn app.main:app --port 8000

# 測試，不需要 API key
uv run pytest -q
```

啟動後可在 `http://127.0.0.1:8000/docs` 直接試問。

<details>
<summary><b>進階用法</b>：Ollama、向量檢索、Docker、重跑評估</summary>

<br>

**Ollama 本機問答**：先啟動 Ollama 並安裝 `qwen3.5:9b-q4_K_M`，再於 `/ask` 傳入：

```json
{"question": "Where is the LLM Zoomcamp Telegram channel?", "provider": "ollama"}
```

本機模式只支援關鍵字檢索。問題過長回傳 422，Ollama 無法使用回傳 503，逾時回傳 504。

**向量檢索**：需要 OpenAI key，在 `/ask` 傳入：

```json
{"question": "Can I still join after the course starts?", "retrieval_backend": "vector"}
```

**Docker**：容器內無法直接連到主機的 Ollama，請改用 OpenAI。

```bash
docker build -t rag-knowledge-assistant .
docker run --rm -p 8000:8000 --env-file .env rag-knowledge-assistant
```

使用 `--env-file` 時，`.env` 的 key 不要加引號。

**重跑關鍵字評估**：

```bash
uv run python -m scripts.evaluate_search --corpus data/evaluation/faq_llm_zoomcamp_139.json --ground-truth data/evaluation/ground_truth.csv --output data/evaluation/search_evaluation_results.csv
```

**重跑向量評估**，會產生 OpenAI 費用：

```bash
uv run python -m scripts.evaluate_vector_search --corpus data/evaluation/faq_llm_zoomcamp_139.json --ground-truth data/evaluation/ground_truth.csv --model text-embedding-3-small --k 5
```

</details>

## 系統架構

```mermaid
flowchart TB
    Q[使用者提問] --> A[FastAPI]
    A --> K[SQLite 關鍵字檢索]
    A --> V[NumPy 向量檢索]
    K --> O[OpenAI 回答]
    V --> O
    K --> L[Ollama 本機回答]
    L --> C[檢查引用來源]
```

### 技術棧

- **API**：Python 3.14、FastAPI
- **檢索**：SQLite FTS、OpenAI Embeddings、NumPy
- **模型**：OpenAI API、Ollama
- **測試與交付**：pytest、Docker、GitHub Actions

### 主要目錄

```text
app/               API 與問答服務
notebooks/         檢索核心、評估工具與學習紀錄
data/evaluation/   固定語料、題目與結果
scripts/           產生題目與執行評估
tests/             自動測試
```

## 設計取捨

1. **不使用向量資料庫**：139 筆資料用 NumPy 即可，少一個需要維護的服務。
2. **保留原本的關鍵字權重**：試過 8 組設定，沒有一組同時改善兩項指標。
3. **調參與最終比較分開**：保留題不參與選擇，避免結果過度樂觀。

## 限制

- 測試題由模型產生並經程式檢查，20 筆抽樣尚未完成人工審核。
- 結果只適用這份語料，不能直接推論到其他知識庫。
- 引用檢查只確認來源存在，回答是否符合內容仍需人工判斷。
- 向量快取不會永久保存，重新啟動後可能要重算。
