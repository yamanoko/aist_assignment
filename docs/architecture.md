# 技術仕様書 (Architecture)

本書は本プロジェクトのテクノロジースタック、開発ツール、技術的制約、パフォーマンス要件を定義する。

---

## 1. テクノロジースタック

### 1.1 言語・ランタイム

| 区分 | 採用 | バージョン目安 | 理由 |
|---|---|---|---|
| 言語 | Python | 3.10 系 (3.10–3.12 互換) | SAM2 / diffusers / lerobot エコシステムが Python 中心。3.10 は SAM2 公式の前提下限。 |
| パッケージ管理 | `uv` (推奨) または `pip` + `venv` | uv 0.4+ | 依存解決が高速。`pyproject.toml` で両方に対応。 |
| 仮想環境 | `.venv/` (gitignore) | - | プロジェクトローカル隔離。 |
| シェル | bash (Git Bash) / PowerShell | Win11 既定 | 開発者主環境。 |

### 1.2 機械学習スタック

| 区分 | ライブラリ / モデル | 採用バージョン目安 | 用途 |
|---|---|---|---|
| 深層学習基盤 | PyTorch | 2.4+ (CUDA 12.1 対応 wheel) | 全 NN モデルのバックエンド |
| 拡散モデル | `diffusers` | 0.30+ | SD2-inpainting パイプライン |
| Transformer | `transformers` | 4.44+ | GroundingDINO 系 / トークナイザ |
| 量子化 LLM | `llama-cpp-python` (CUDA build) | 0.3+ | Qwen2.5-7B-Instruct GGUF 推論 |
| セグメンテーション | `sam2` (公式 facebookresearch/sam2) | main 相当 | 動画マスクトラッキング |
| 接地検出 | `groundingdino` (IDEA-Research) または HF `IDEA-Research/grounding-dino-tiny` | 最新 | テキスト→bbox |
| 画像 I/O | `Pillow`, `numpy` | 安定版 | フレーム処理 |
| 動画 I/O | `imageio[ffmpeg]` (推奨) または `av` (PyAV) | 安定版 | mp4 ↔ frames |
| 表データ | `pyarrow`, `pandas` | 安定版 | parquet 読み書き |
| 設定 | `pydantic` v2, `pyyaml` | 安定版 | 型付き config |
| ロギング | 標準 `logging` + `rich` | 安定版 | 構造化 + 人間可読 |

### 1.3 採用モデル一覧 (VRAM プロファイル別)

開発機の VRAM が約 6GB であるため、**`low` プロファイルを既定**とし、VRAM 余裕がある環境向けに `mid` / `high` を選択可能とする。

| 用途 | low (~6GB, 既定) | mid (~14GB) | high (24GB+) |
|---|---|---|---|
| プロンプト LLM | Qwen2.5-3B-Instruct GGUF Q4_K_M (約 2GB) もしくは CPU 実行 | Qwen2.5-7B-Instruct GGUF Q4_K_M (約 4.5GB) | Qwen2.5-7B-Instruct GGUF Q5_K_M |
| Grounding | GroundingDINO-tiny | GroundingDINO-tiny | GroundingDINO-tiny / base |
| 動画セグメンテーション | SAM2.1 tiny (`sam2.1_hiera_tiny.pt`, 約 0.15GB) | SAM2.1 base_plus (約 1.5GB) | SAM2.1 large |
| Inpainting | SD 1.5 inpainting fp16 + attention/vae slicing + `enable_model_cpu_offload()` | SD2 inpainting fp16 + attention slicing | SD2 inpainting fp16 |
| 期待 VRAM ピーク | 約 4.5 GB | 約 10 GB | 約 18 GB |

ステージ間で順次 (un)load + プロファイルに応じたモデル選択 / オフロード設定で、6GB VRAM 環境でも 1 台の GPU に収まる。プロファイルは `vram_profile: low|mid|high` で切替。

---

## 2. 開発ツールと手法

### 2.1 開発ツール

| 区分 | ツール | 役割 |
|---|---|---|
| エディタ / IDE | VS Code (利用者選択) | コード編集 |
| Lint | `ruff` | 静的解析 + フォーマット |
| 型チェック | `mypy` (strict-optional) | 型整合 |
| テスト | `pytest`, `pytest-mock` | 単体・スモークテスト |
| 依存定義 | `pyproject.toml` (PEP 621) | 単一ソース |
| プリコミット | (任意) `pre-commit` + `ruff`, `mypy` | コミット前検査 |

### 2.2 開発手法・運用

- **トランクベース開発:** `main` 1 本。短命作業ブランチ → PR → squash merge。  
- **作業単位ドキュメント駆動:** `.steering/[YYYYMMDD]-[title]/` を作業前に必ず作成（CLAUDE.md 規約）。
- **段階レビュー:** ドキュメント・コード共にステージごとに承認を取る。
- **テスト駆動度:** 重要な I/O 層 (LeRobot v2 reader/writer, parquet 列付け替え) には合成データを使った単体テスト必須。モデル系 (LLM/GD/SAM2/SD) はモック可能なインタフェースで包む。

### 2.3 ディレクトリ運用

- `models/` 配下にローカルモデルを配置（gitignore）。`scripts/download_models.py` で取得。
- `work/` 配下に中間生成物を出力（gitignore）。
- `.steering/` は履歴として保持（コミット対象）。

---

## 3. 技術的制約と要件

### 3.1 ハードウェア制約

| 項目 | 想定 | 影響 |
|---|---|---|
| GPU (最低) | NVIDIA 6 GB VRAM (例: RTX 2060 / 3050 / 3060 6GB) | `low` プロファイルを既定。CPU offload + slicing + 小型モデル変種を強制 |
| GPU (標準) | NVIDIA 12-16 GB VRAM (例: RTX 4070Ti / 3080) | `mid` プロファイル。ステージ単位 lifecycle |
| GPU (上位) | NVIDIA 24 GB+ VRAM | `high` プロファイル。slicing 無し / 大型モデル可 |
| RAM | 16 GB 以上推奨 (32 GB 推奨) | フレーム展開 + マスク列保持で短時間ピーク有り。CPU offload 時はさらに増 |
| ストレージ | SSD 推奨 100 GB+ 余裕 | 動画 + 中間 PNG マスクで嵩む |
| OS | Linux (Ubuntu 22.04 LTS) と Windows 11 を同等にサポート | パスは `pathlib`、ffmpeg は `imageio-ffmpeg` 同梱版で OS 差を吸収 |
| CUDA | 12.1+ | PyTorch / llama-cpp-python の wheel と整合 |

### 3.2 ソフトウェア制約

- ローカル完結: モデル取得時を除きインターネット不要。
- 外部 API 呼び出し禁止 (オフライン要件)。
- 既存 LeRobot v2 データセットを破壊しない（read-only オープン）。

### 3.3 セキュリティ要件

- 入力 config の path は `resolve()` 後に許可ベース（input_root / work_dir / output_root）外を参照していないか検証。
- LLM 出力をシェルや eval に渡さない。プロンプトは文字列としてのみ扱う。
- pickle 経由でモデルロードする際は信頼できるチェックポイントのみ（公式リポジトリ／HF Hub の正規 ID）。

### 3.4 ライセンス上の制約

| モデル | ライセンス | 留意点 |
|---|---|---|
| Qwen2.5 | Apache-2.0 系 (Qwen License 確認) | 商用可・モデル名表記 |
| GroundingDINO | Apache-2.0 | 制限少 |
| SAM2 | Apache-2.0 | 制限少 |
| SD2-inpainting | CreativeML Open RAIL-M | 用途制限あり、出力配布時要確認 |
| LeRobot データセット | データセット個別 | 出力データセット再配布は本ツールの責任範囲外 |

---

## 4. パフォーマンス要件

### 4.1 目標スループット (RTX 4070Ti, 1080p 動画想定)

| ステージ | 目標 |
|---|---|
| Stage1 (Prompts) | 5 件生成で 30 秒以内 |
| Stage2 (Masks) | 1 エピソード (200 frame, 1 cam) あたり 60 秒以内 |
| Stage3 (Inpaint) | 1 エピソード × 1 prompt × 1 cam (200 frame, 30 step) で 5 分以内 |
| Stage4 (Assemble) | 100 エピソード規模で 3 分以内 (純コピー I/O 律速) |

絶対値は GPU / SSD / 解像度に強く依存するため、上記は「概ねこのオーダーで動く」事を確認する目安。

### 4.2 メモリ運用

- SD2: `enable_attention_slicing()` を既定 ON。`xformers` が利用可能なら `enable_xformers_memory_efficient_attention()` を試行。
- SAM2: 動画長 T が大きい場合はチャンク分割 (例: 64 frame) で逐次推論。
- Qwen: `n_gpu_layers` を VRAM 余剰に応じて全層 GPU オフロード（Q4_K_M なら 32 層程度）。

### 4.3 並列性

- ステージ内は逐次（同 GPU を使うため）。
- I/O のみのフレーム展開・マスク PNG 書き出しは ProcessPool で軽く並列化（CPU 余剰活用）。

### 4.4 観測性

- 構造化ログ (`<work_dir>/run.jsonl`) と人間向け `rich` ログを併用。
- 各ステージ開始/終了時に GPU メモリ使用量 (`torch.cuda.memory_allocated`) を記録。

---

## 5. 例外処理ポリシー

- **回復可能エラー** (フレーム単位失敗、bbox 検出失敗) は WARN ログ + `skipped.jsonl` 記録 + 処理継続。
- **致命エラー** (config 不正、入力データセット欠損、出力先書き込み不可) は即座に例外送出 + プロセス停止。
- **OOM** は (a) attention slicing 強制 ON で 1 回再試行 → (b) それでも失敗ならエピソード単位 skip。

---

## 6. 将来拡張時の技術選択ガイド

| 拡張 | 候補 |
|---|---|
| 時間一貫性 | AnimateDiff / Stable Video Diffusion (要 24GB+ VRAM) |
| マスク高速化 | EfficientSAM, MobileSAM |
| プロンプト高度化 | Vision-Language Model (Qwen2.5-VL) で対象オブジェクトを画像から自動命名 |
| バッチ実行 | Ray / Dask で複数エピソード並列 (複数 GPU 前提) |
| 公開 | HuggingFace Hub への push (`huggingface_hub`) |

これらは MVP スコープ外。`pipeline/` のステージ境界が明確であればプラガブルに差し替え可能な設計とする。
