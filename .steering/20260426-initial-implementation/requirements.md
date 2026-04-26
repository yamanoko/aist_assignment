# 初回実装要求定義 (Initial Implementation Requirements)

作業: **20260426-initial-implementation**
作成日: 2026-04-26

本書は本ステアリングディレクトリで扱う「初回実装」作業の要求内容を定義する。永続的ドキュメント (`docs/`) で定義された要件のうち、本作業のスコープに含めるものを明示する。

---

## 1. 作業の目的

`docs/product-requirements.md` で定義した MVP（LeRobot v2 データセットに対する GenAug/ROSIE 風の視覚的データ拡張パイプライン）を、コードとしてゼロから立ち上げる。完了時点で「白い紙コップのテクスチャを変えた拡張データセット」が、ローカル環境のコマンド 1 本で生成できる状態にする。

---

## 2. 含める機能 (In Scope)

`docs/product-requirements.md` の F-01〜F-10 を全て対象とする。

| ID | 機能 | 本作業での扱い |
|---|---|---|
| F-01 | LeRobot v2 データセット読み込み | フル実装 |
| F-02 | テキストプロンプト自動生成 (Qwen) | フル実装 (フォールバックテンプレート含む) |
| F-03 | テキスト接地セグメンテーション (GroundingDINO) | フル実装 |
| F-04 | 動画マスク追跡 (SAM2 video predictor) | フル実装 |
| F-05 | テキスト+マスク条件 inpainting (SD2) | フル実装 |
| F-06 | 動画再エンコード | フル実装 |
| F-07 | データセット組み立て | フル実装 |
| F-08 | ステージ単位再開 (state.json) | フル実装 |
| F-09 | スキップハンドリング (skipped.jsonl) | フル実装 |
| F-10 | CLI (5 サブコマンド) | フル実装 |

加えて以下を本作業で実装する。

- `scripts/download_models.py`: 必要モデル (GGUF / GroundingDINO / SAM2 / SD2) の取得スクリプト
- `scripts/inspect_dataset.py`: ローカル LeRobot v2 データセット検査スクリプト
- `tests/`: 合成データを使った単体・往復・スモーク E2E テスト
- `README.md`: セットアップと使い方

---

## 3. 含めない機能 (Out of Scope)

- AnimateDiff / SVD 等の動画拡散モデル (時間一貫性は MVP の「同 seed + 同 prompt + tight mask」で対応)
- HuggingFace Hub への push (ローカル書き出しのみ)
- ポリシー学習側コード
- マルチ GPU / 分散実行
- リアルタイム処理
- Web UI / HTTP API
- 環境変数による設定上書き (pydantic-settings)
- 実モデルを必須とする CI 構築 (テストはモック注入で実モデル不要に)

---

## 4. 受け入れ条件 (Acceptance Criteria)

`docs/product-requirements.md` の AC-01〜AC-08 をそのまま本作業の受け入れ条件とする。

| ID | 条件 | 検証方法 |
|---|---|---|
| AC-01 | `python -m lerobot_augment run --config configs/default.yaml` で全ステージが完走する | ローカル小規模実データで実行 |
| AC-02 | 出力 `meta/info.json` の `total_episodes` が「元 + 拡張」と一致 | `scripts/inspect_dataset.py` で検証 |
| AC-03 | 拡張行に対応する parquet と動画ファイルが揃う | `scripts/inspect_dataset.py` で全行検証 |
| AC-04 | 拡張エピソードの parquet `action` / `observation.state` が元と完全一致 (index 列除く) | `tests/test_lerobot_v2_io.py` で検証 |
| AC-05 | 拡張動画の解像度・fps・フレーム数が元と一致 | `tests/test_smoke_pipeline.py` で検証 |
| AC-06 | セグメンテーション失敗エピソードは `skipped.jsonl` に記録され、出力には含まれない | 単体テストで検証 |
| AC-07 | 各ステージは中間成果物が既にあれば skip する | スモークテストで二回実行し時間差を確認 |
| AC-08 | `tests/test_smoke_pipeline.py` が 1 episode 合成データで通る | `pytest -m "not slow"` |

加えて本作業特有の条件:

| ID | 条件 |
|---|---|
| AC-09 | `scripts/download_models.py --check` で必要モデルの存在確認ができる |
| AC-10 | `scripts/inspect_dataset.py --root <path>` で `meta/info.json`、エピソード数、カメラ一覧、最初の parquet の特徴量一覧が表示される |
| AC-11 | `pytest -m "not slow"` が CI 想定環境（実モデル無し）で全 PASS |
| AC-12 | `ruff check .` と `ruff format --check .` が通る |
| AC-13 | リポジトリ内の全ファイルに個人絶対パス (`C:\Users\<name>\...`, `/home/<name>/...` 等) が含まれない (grep 検査) |
| AC-14 | `configs/default.yaml` のパスは全て **リポジトリ相対** または **環境変数展開** で記述されている |
| AC-15 | README に Ubuntu / Windows 双方のセットアップ手順 (uv / pip + CUDA 注意点) が記載されている |
| AC-16 | 別マシン (例: Ubuntu) で `git clone` → README 手順 → `pytest -m "not slow"` が PASS することが README の verification 節で明示されている |
| AC-17 | `vram_profile: low` で `python -m lerobot_augment run` が 6GB VRAM 環境で OOM 無しに完走する |
| AC-18 | `pytest` (slow 除外) は GPU 無し / VRAM 0GB の環境でも全 PASS |
| AC-19 | `pytest -m slow` は 6GB VRAM 環境で全 PASS する (実モデルテストは `low` プロファイル最小モデルのみ使用) |

---

## 5. 制約事項

### 5.1 移植性 (重要)

本リポジトリは **git clone で他デバイス (Ubuntu 等) に展開して動作する** ことを必須条件とする。現在の開発機固有のパスに依存した実装を作らない。

具体的に以下を遵守する。

- **絶対パスをコードや config に書かない**: 入力データセット / モデル / 出力先は全て config 経由。`configs/default.yaml` は **リポジトリ相対パス** または **環境変数展開 (`${HOME}` `${LEROBOT_DATA_ROOT}` 等)** で記述。
- **ホームディレクトリ前提を作らない**: 特定ユーザの Windows 固有パス (`C:\Users\<name>\...`) を含めない。
- **OS 固有コマンドを使わない**: シェル呼び出しは禁止。動画 I/O は `imageio[ffmpeg]` を使い ffmpeg バイナリ同梱版に統一 (Win/Linux で同一挙動)。
- **改行・エンコーディング**: ファイル全 UTF-8 (BOM 無し) / LF。`.gitattributes` で強制。
- **パス操作**: `pathlib.Path` を徹底 (`os.path` / 文字列結合禁止)。`Path.as_posix()` は表示用にのみ使用。
- **依存解決**: `pyproject.toml` のみで Win/Linux 双方インストール可能。CUDA 版 PyTorch / `llama-cpp-python` は OS 別ホイール手順を README に記載するが、コード自体は両 OS で同一。
- **READMEに Ubuntu/Windows 双方のセットアップ手順を併記** (uv / pip 両方、CUDA 12.x 想定)。
- **モデル配置**: デフォルトはリポジトリ直下 `./models/` だが、`configs/default.yaml` で `model_dir` を変更すれば任意配置可。`scripts/download_models.py` は `--dest` で配置先を指定可能。
- **作業ディレクトリ**: デフォルトはリポジトリ直下 `./work/`。同様に config で変更可。
- **テスト**: `pytest` がモデル無しで PASS することを Win/Linux 双方で確認可能な状態にする (`@pytest.mark.slow` で実モデル分離)。

### 5.2 その他制約

- ターゲット OS: Linux (Ubuntu 22.04 LTS 想定) と Windows 11 の **両方を同等に正式サポート**。
- 実データセット・モデル本体はリポジトリにコミットしない (`.gitignore`)。
- 実モデルダウンロードはネットワーク必須だが、推論実行時はローカル完結。
- リポジトリ自体は機微情報を含まず、そのまま public に出来る状態を保つ（個人パス・トークン・データセットを含めない）。

### 5.3 GPU VRAM プロファイル (重要)

開発機の VRAM が **約 6GB** であるため、**ローカル開発機での動作を必須**とする。一方クラウド GPU 等の大 VRAM 環境ではより高品質モードを使えるよう、設定で切替できる多段プロファイルを採用する。

| プロファイル | 想定 VRAM | LLM | Seg | Inpaint | 用途 |
|---|---|---|---|---|---|
| `low` (デフォルト) | 〜6GB | Qwen2.5-3B-Instruct GGUF Q4_K_M (約 2GB) または CPU | GroundingDINO-tiny + SAM2-tiny (`sam2.1_hiera_tiny.pt`, 約 150MB) | SD 1.5 inpainting (`runwayml/stable-diffusion-inpainting`, fp16, attention/vae slicing + CPU offload) | 開発機・低 VRAM ノート |
| `mid` | 12-16GB | Qwen2.5-7B GGUF Q4_K_M | GroundingDINO-tiny + SAM2 base_plus | SD2-inpainting fp16 + attention slicing | 標準 |
| `high` | 24GB+ | Qwen2.5-7B GGUF Q5_K_M | GroundingDINO + SAM2 large | SD2-inpainting fp16, slicing 無し | クラウド・本番 |

ステージ単位の順次ロード (3 モデル同時ロード禁止) は全プロファイル共通。`low` プロファイルでは追加で:
- SD パイプラインの `enable_model_cpu_offload()` を有効化（GPU↔CPU 自動オフロードで実 VRAM を 4GB 弱に抑制）。
- LLM は GGUF を **CPU で実行** する選択肢を `models.qwen.n_gpu_layers: 0` で持たせる (時間はかかるが OOM 回避優先)。
- マスク erosion・PIL 画像変換は CPU で行う。
- `inpaint.resolution` を 512 固定（SD1.5 ネイティブ）にして VRAM ピークを抑える。

### 5.4 テストの低 VRAM 配慮

- **既定の `pytest`** は `@pytest.mark.slow` を除外し、**Fake モデル注入** で全ステージを通す → GPU 不要。
- **`@pytest.mark.slow`** に分類する実モデルテストは `low` プロファイルの最小モデル (SAM2-tiny / GroundingDINO-tiny / SD1.5-inpainting / Qwen-3B) を使い、6GB VRAM で OOM しない構成にする。
- 実モデルテスト内では (a) 小解像度 (256×256) (b) 1 frame のみ (c) `num_inference_steps=10` 程度に絞り、ピーク VRAM をさらに抑える。
- スモーク E2E (`test_smoke_pipeline.py`) は **必ず Fake モデルで** 実行 (CI / 別マシンでも GPU 不要)。

---

## 6. ユーザーストーリー (再掲・本作業に絞る)

- **US-01:** ローカルの LeRobot v2 データセットと config を指定するだけで、視覚的に多様化された新データセットが得られる。
- **US-02:** 生成プロンプトを `prompts.json` で確認・手編集して再利用できる (ステージ分離 + `--force` 制御)。
- **US-03:** 拡張処理が途中で失敗しても、最後に成功したステージから再開できる (`state.json`)。
- **US-04:** 出力データセットが既存の `lerobot` ライブラリの DataLoader で無改修に読める。
- **US-05:** あるエピソードのセグメンテーションが失敗しても、そのエピソードだけ拡張をスキップして他は処理が続く。

---

## 7. 成果物一覧

完了時に以下が揃う。

```
aist_assignment/
├── README.md                                 # 新規
├── pyproject.toml                            # 新規
├── .gitignore                                # 新規
├── configs/default.yaml                      # 新規
├── src/lerobot_augment/                      # 全ファイル新規
├── scripts/
│   ├── download_models.py                    # 新規
│   └── inspect_dataset.py                    # 新規
├── tests/                                    # 新規
└── .steering/20260426-initial-implementation/
    ├── requirements.md                       # 本ファイル
    ├── design.md                             # 次に作成
    └── tasklist.md                           # 次に作成
```

`docs/` 6 ファイルは作成済 (本作業の前段で完了)。

---

## 8. 永続的ドキュメントへの影響

本作業は MVP 初回実装であり、`docs/` で定義された要件・設計を**そのまま実装**する。永続的ドキュメントの**更新は発生しない**見込み。

実装中に設計の変更が必要になった場合は、まず該当する `docs/*.md` を更新→承認→本作業の `design.md` / `tasklist.md` を追従、というフローを取る。
