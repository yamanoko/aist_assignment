# リポジトリ構造定義書 (Repository Structure)

本書は本プロジェクトのフォルダ・ファイル構成、各ディレクトリの役割、ファイル配置ルールを定義する。`functional-design.md` のコンポーネント分割と 1 対 1 で対応する。

---

## 1. トップレベル構成

```
aist_assignment/
├── CLAUDE.md                       # プロジェクトメモリ (既存)
├── README.md                       # セットアップ・使い方
├── pyproject.toml                  # 依存定義 (PEP 621), ruff/mypy/pytest 設定
├── .gitignore
├── .python-version                 # 任意 (uv / pyenv 用)
│
├── docs/                           # 永続的ドキュメント (CLAUDE.md 規定)
│   ├── product-requirements.md
│   ├── functional-design.md
│   ├── architecture.md
│   ├── repository-structure.md
│   ├── development-guidelines.md
│   └── glossary.md
│
├── .steering/                      # 作業単位ドキュメント (CLAUDE.md 規定)
│   └── 20260426-initial-implementation/
│       ├── requirements.md
│       ├── design.md
│       └── tasklist.md
│
├── configs/                        # 実行時設定
│   └── default.yaml
│
├── src/lerobot_augment/            # アプリ本体 (src レイアウト)
│   ├── __init__.py
│   ├── __main__.py                 # python -m lerobot_augment エントリ
│   ├── cli.py                      # サブコマンド定義
│   ├── config.py                   # AppConfig (pydantic v2)
│   │
│   ├── dataset/
│   │   ├── __init__.py
│   │   ├── lerobot_v2.py           # Reader / Writer / MetaUpdater
│   │   ├── parquet_io.py           # parquet 読み書き、index 列付け替え
│   │   └── video_io.py             # mp4 ↔ frames (imageio-ffmpeg)
│   │
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── qwen_llamacpp.py        # PromptGenerator
│   │
│   ├── segmentation/
│   │   ├── __init__.py
│   │   ├── grounding_dino.py       # text -> bbox
│   │   └── sam2_tracker.py         # bbox -> mask 列
│   │
│   ├── inpainting/
│   │   ├── __init__.py
│   │   └── sd2_inpaint.py          # SD2-inpainting wrapper
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── stage_prompts.py
│   │   ├── stage_masks.py
│   │   ├── stage_inpaint.py
│   │   ├── stage_assemble.py
│   │   └── orchestrator.py         # ステージ DAG + state.json
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py              # 構造化 + rich
│       ├── seed.py                 # 全乱数固定
│       └── paths.py                # 安全なパス操作 (traversal 防止)
│
├── scripts/                        # 補助スクリプト (アプリ本体外)
│   ├── download_models.py          # GGUF / GD / SAM2 / SD2 取得
│   └── inspect_dataset.py          # ローカル LeRobot v2 検査
│
├── tests/                          # pytest
│   ├── __init__.py
│   ├── conftest.py                 # 合成データ fixture
│   ├── test_config.py
│   ├── test_lerobot_v2_io.py       # 往復テスト
│   └── test_smoke_pipeline.py      # 1 episode E2E
│
├── models/                         # ローカルモデル置き場 (gitignore)
│   ├── llm/qwen2.5-7b-instruct-q4_k_m.gguf
│   ├── grounding_dino/
│   ├── sam2/
│   └── sd2_inpainting/
│
└── work/                           # 中間生成物 (gitignore)
    ├── prompts.json
    ├── masks/...
    ├── inpainted_videos/...
    ├── skipped.jsonl
    ├── state.json
    └── run.jsonl
```

---

## 2. 各ディレクトリの役割

| ディレクトリ | 役割 | git 管理 |
|---|---|---|
| `docs/` | 永続的ドキュメント。アプリ全体の「何を/どう作るか」 | ◯ |
| `.steering/` | 作業単位ドキュメント。日付＋タイトルで識別 | ◯ |
| `configs/` | 実行時設定 YAML。デフォルト + ユーザ用 override 可 | ◯ |
| `src/lerobot_augment/` | アプリ本体。src レイアウトで pip インストール対応 | ◯ |
| `scripts/` | アプリ外の補助スクリプト (モデル取得・データ検査) | ◯ |
| `tests/` | pytest によるテスト | ◯ |
| `models/` | ダウンロード済みモデル | ✗ (gitignore) |
| `work/` | 中間成果物・ログ・キャッシュ | ✗ (gitignore) |

---

## 3. src レイアウト採用理由

- 開発中に `import lerobot_augment` がリポジトリ直下のモジュールを誤って解決するのを防ぐ。
- editable install (`pip install -e .`) 時もパッケージ境界が明確。
- パッケージ名 (`lerobot_augment`) はディストリ名と一致させる (PEP 423)。

---

## 4. ファイル配置ルール

### 4.1 モジュール配置の原則

- **1 ファイル 1 主クラス**: 例外は小さなデータクラス・enum。
- **副作用を持つコードは `pipeline/` または `scripts/` に閉じ込める**。`dataset/` `prompts/` `segmentation/` `inpainting/` は呼び出し可能なライブラリ層として副作用を最小化する。
- **モデルロードは Context Manager**: `__enter__` で重み読込、`__exit__` で `del` + `torch.cuda.empty_cache()`。
- **設定は config.py の `AppConfig` を経由**。コード内に「設定値の散在」を作らない。

### 4.2 命名規則 (詳細は `development-guidelines.md`)

- モジュール / 関数 / 変数: `snake_case`
- クラス / 型エイリアス: `PascalCase`
- 定数: `UPPER_SNAKE_CASE`
- 内部実装: 先頭 `_` プレフィクス

### 4.3 import 規則

- 相対 import は同じサブパッケージ内のみ。サブパッケージ間は絶対 import (`from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader`)。
- 循環 import を避けるため `pipeline/` は他層に依存するが、他層は `pipeline/` を参照しない。

### 4.4 ドキュメント配置ルール (CLAUDE.md 準拠)

- 永続ドキュメントは `docs/` 直下のみ。サブディレクトリを作らない（`docs/images/` を除く）。
- 図は対応する `.md` ファイル内に Mermaid または ASCII で直接記述。
- 作業単位ドキュメントは `.steering/[YYYYMMDD]-[title]/` に 3 ファイル (`requirements.md`, `design.md`, `tasklist.md`) を配置。

### 4.5 scripts/ と src/ の境界

- `src/` 配下は `python -m lerobot_augment` で呼ばれるアプリ本体。再利用可能な API を提供。
- `scripts/` 配下は CLI ワンショット。`src/` を import して使う。アプリ本体に組み込まない補助処理 (モデル DL、データ検査) はここに置く。

### 4.6 テスト配置

- `tests/` 直下にフラットに配置 (規模が小さいため)。
- 命名は `test_<対象モジュール名>.py`。
- 重い実モデル依存テストは `@pytest.mark.slow` を付け、デフォルトの `pytest` 実行から除外。

### 4.7 アーティファクト・モデル

- `models/` 配下のサブディレクトリは `scripts/download_models.py` が作成。手動配置不要。
- `work/` は実行時に自動作成。クリーンアップは `scripts/clean_work.py` (将来) または手動 `rm -rf work/`。

---

## 5. .gitignore 方針 (抜粋)

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.mypy_cache/

models/
work/
*.gguf
*.safetensors
*.pt
*.bin
*.mp4
*.parquet

# ただし tests/ 配下の小さな fixture mp4 / parquet は許可
!tests/**/*.mp4
!tests/**/*.parquet
```

---

## 6. 拡張時のディレクトリ追加ルール

- 新規ステージ追加時: `src/lerobot_augment/pipeline/stage_<name>.py` を追加し `orchestrator.py` に組み込む。
- 新規モデル系ラッパ: 既存サブパッケージ (`segmentation/`, `inpainting/`, `prompts/`) に追加。横断するなら新サブパッケージ作成。
- 新規 CLI: `cli.py` のサブコマンドを増やす。`__main__.py` は触らない。
- 新規作業単位: `.steering/[YYYYMMDD]-[新タイトル]/` を作り 3 ファイル作成 (CLAUDE.md 規約)。
