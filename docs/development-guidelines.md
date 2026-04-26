# 開発ガイドライン (Development Guidelines)

本書は本プロジェクトのコーディング規約、命名規則、テスト規約、Git 規約を定義する。`architecture.md` のツール選定 (ruff / mypy / pytest) に整合させる。

---

## 1. コーディング規約

### 1.1 言語・スタイル

- **Python 3.10+ 構文を採用**: `match`, `X | Y` ユニオン型、`list[T]` ジェネリクスを優先 (`typing.List` は使わない)。
- **フォーマッタ**: `ruff format` (line length = 100)。
- **静的解析**: `ruff check` (E, F, I, B, UP, SIM, RUF を有効)。
- **型注釈必須**: 公開関数・メソッド・クラス属性は完全な型注釈。`Any` は最終手段。
- **型チェック**: `mypy --strict` (徐々に。MVP では `--strict-optional` から開始)。
- **f-string** を優先。`%` フォーマット、`.format()` は使わない。
- **pathlib 必須**: パス操作で `os.path` は使わない。
- **dataclass / pydantic**: 内部構造体は `dataclass(frozen=True, slots=True)`、外部 I/O (config/JSON) は pydantic v2。

### 1.2 例外・エラー処理

- 具象例外を使う (`ValueError`, `FileNotFoundError`)。`bare except` 禁止。
- `pipeline/` 層は復帰可能エラーを内部で握って WARN ログ + `skipped.jsonl` 記録。
- `dataset/` `prompts/` `segmentation/` `inpainting/` は基本的に例外を上に投げる。
- 致命エラーは独自 `class FatalError(RuntimeError)` を定義し orchestrator が catch して終了コード 1。

### 1.3 ロギング

- `logging.getLogger(__name__)` をモジュール冒頭で取得。`print` 禁止 (CLI ヘルプ等を除く)。
- 構造化フィールドは `logger.info("stage1_done", extra={"prompts": n})` のように `extra` で。
- 機微情報 (絶対パスの home ディレクトリより上、トークン等) はログに出さない。

### 1.4 並行・I/O

- ステージ内のモデル推論は **同期・逐次**（GPU 直列利用）。
- ファイル I/O のみの並列化は `concurrent.futures.ProcessPoolExecutor` を使う。`max_workers` は config で調整可能。
- `asyncio` は本 MVP では使わない。

### 1.5 設定

- 全設定は `config.py` の `AppConfig` (pydantic) に集約。コード内に「設定値リテラル」を散らさない。
- 設定は YAML → `AppConfig.model_validate(...)` で読み込み。型エラーは即停止。
- 環境変数による上書きは MVP 範囲外（必要になれば pydantic-settings を導入）。

### 1.6 コメント方針

- WHY を書く。WHAT は識別子で表現する。
- public 関数の docstring は **1〜3 行、Google スタイル簡略形**で十分。
- 「TODO:」コメントは課題 ID 付きでのみ許可。

### 1.7 セキュリティ

- 入力 path は `Path.resolve()` 後に `is_relative_to()` で許可ベース外を弾く（`utils/paths.py` に集約）。
- LLM 出力をシェル / `eval` / `exec` に渡さない。
- pickle 由来のチェックポイントは公式リポジトリのもののみ。

---

## 2. 命名規則

| 対象 | 規則 | 例 |
|---|---|---|
| モジュール | `snake_case`、短く | `lerobot_v2.py`, `sd2_inpaint.py` |
| パッケージ | `snake_case` | `pipeline`, `segmentation` |
| 関数・メソッド | `snake_case`、動詞句 | `load_episodes`, `inpaint_frame` |
| クラス | `PascalCase` | `LeRobotV2Reader`, `SD2Inpainter` |
| 定数 | `UPPER_SNAKE_CASE` | `DEFAULT_FPS`, `MAX_RETRIES` |
| 内部 | 先頭 `_` | `_chunk_id_for(episode_index)` |
| 型エイリアス | `PascalCase` | `Bbox`, `MaskArray` |
| ジェネリクス TypeVar | 単一大文字 | `T`, `K`, `V` |
| ファイル (生成物) | `episode_NNNNNN.parquet` 等 LeRobot 命名に従う | `episode_000123.parquet` |

### 2.1 LeRobot v2 互換命名

入出力のパス命名は LeRobot v2 規約に厳密に従う。

```
data/chunk-000/episode_000000.parquet
videos/chunk-000/observation.images.<camera>/episode_000000.mp4
```

zero-pad 6 桁、`chunk-XXX` は 3 桁、特徴量カラム名は `observation.state`, `action`, `observation.images.<camera>` 等の dot 区切り。

---

## 3. スタイリング規約 (CLI 出力 / ログ)

- ステージ境界で `rich` の `Rule` または `Panel` で視覚的に区切る。
- 進捗は `rich.progress.Progress` を 1 つのオーケストレータインスタンスで一元管理。
- カラー: `INFO=cyan`, `WARN=yellow`, `ERROR=red`, `DONE=green`。
- 長い path は短縮表示 (`~/...`) するが、ログファイルには絶対パスで出す。

---

## 4. テスト規約

### 4.1 階層

| 種類 | 配置 | 目的 |
|---|---|---|
| 単体テスト | `tests/test_<module>.py` | I/O・純粋関数の正しさ |
| 往復テスト | `tests/test_lerobot_v2_io.py` | データセット書き出し→再読み込みで一致 |
| スモーク E2E | `tests/test_smoke_pipeline.py` | 1 episode/1 frame/1 prompt の通し |

### 4.2 fixture 方針

- `tests/conftest.py` で **合成 LeRobot v2 データセット** を生成する fixture を提供 (3 frame × 1 episode、64×64 画像、ダミー state/action)。
- モデル系ラッパ (`PromptGenerator`, `GroundingDINOWrapper`, `SAM2VideoTracker`, `SD2Inpainter`) は `Protocol` を切り、テストでは `Fake*` 実装を注入する（実モデルロード回避）。
- 実モデル必須テストは `@pytest.mark.slow` を付与し、`pytest -m "not slow"` をデフォルト実行とする。

### 4.3 アサーション

- 数値比較は `numpy.testing.assert_allclose` を優先。
- parquet 列値の一致は `pd.testing.assert_frame_equal` または列ごとの `np.array_equal`。
- 画像/マスクは shape + dtype + 範囲を検査。

### 4.4 テストのスコープ目安

- カバレッジ目標: `dataset/` `pipeline/` で 70% 以上。モデル直叩き層は対象外。
- 1 テストは 1 振る舞いを検証。AAA (Arrange-Act-Assert) を意識。

### 4.5 実行コマンド

```bash
pytest                    # 通常 (slow を除外)
pytest -m slow            # 重い実モデル含む
pytest --maxfail=1 -x     # 最初の失敗で停止
ruff check . && ruff format --check . && mypy src/
```

---

## 5. Git 規約

### 5.1 ブランチ

- `main` を保護ブランチとし、直接 push 禁止 (個人運用でも PR 経由)。
- 作業ブランチ命名: `feat/<short-topic>`, `fix/<short-topic>`, `docs/<short-topic>`, `chore/<short-topic>`。
- 1 PR は 1 トピック。LoC 目安 400 行以下。

### 5.2 コミットメッセージ

Conventional Commits の簡略形に従う。

```
<type>(<scope>): <subject>

<body (optional, 何故/影響)>
```

- type: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`
- scope (任意): `dataset`, `prompts`, `segmentation`, `inpainting`, `pipeline`, `cli`, `docs`
- subject: 命令形・現在形・小文字始まり・末尾ピリオド無し
- 例:
  - `feat(pipeline): add stage_masks orchestration`
  - `fix(dataset): correct episode index padding to 6 digits`
  - `docs: add functional design`

### 5.3 PR

- タイトル＝代表コミットメッセージ。
- 本文に「目的」「変更点」「検証方法」を含める。
- 関連する `.steering/...` ディレクトリへのリンクを書く。
- レビュー後 squash merge。

### 5.4 タグ・リリース

- セマンティックバージョニング (`v0.1.0` から開始)。
- MVP 完成時点で `v0.1.0` をタグ付け。

### 5.5 .gitignore (抜粋、`repository-structure.md` と整合)

```
.venv/, __pycache__/, *.pyc
.pytest_cache/, .ruff_cache/, .mypy_cache/
models/, work/
*.gguf, *.safetensors, *.pt, *.bin
*.mp4, *.parquet
!tests/**/*.mp4
!tests/**/*.parquet
```

---

## 6. ドキュメント規約 (CLAUDE.md 補足)

- 永続ドキュメントの大幅変更は PR で `docs:` コミットとして提出し、レビューを通す。
- 作業単位ドキュメントは作業ブランチに含めて PR とし、merge 後も履歴として残す。
- 図はテキスト Mermaid を優先。バイナリ画像は `docs/images/` に最小限。

---

## 7. 依存追加ポリシー

- 新規依存追加時は (1) 必要性 (2) ライセンス (3) メンテ状況 を `pyproject.toml` 編集の PR 説明に書く。
- バージョンは下限固定 (`>=`) を基本とし、上限は破壊的変更が予期される場合のみ。
- 重い ML 依存 (PyTorch, diffusers, sam2, llama-cpp-python) は `extras` 化を将来的に検討するが、MVP は単一インストールで OK。

---

## 8. 性能・メモリ規約

- GPU を持つコードは `torch.cuda.is_available()` で分岐し、CPU フォールバックを許容 (テスト用)。
- `torch.no_grad()` または `inference_mode()` を推論コードで必須化。
- ステージ終了時に `del model; torch.cuda.empty_cache()` を必ず実行（Context Manager の `__exit__` に集約）。
- `torch.float16` を SD2 / SAM2 で標準採用。`bfloat16` は GPU が対応する場合のみ optin。
