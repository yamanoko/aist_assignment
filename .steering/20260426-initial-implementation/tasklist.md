# 初回実装タスクリスト (Initial Implementation Tasklist)

作業: **20260426-initial-implementation**
作成日: 2026-04-26

本書は `requirements.md` / `design.md` を実装するための具体的タスクと完了条件を定義する。チェックボックス `[ ]` を `[x]` に更新しながら進める。

---

## 進捗サマリ

| 区分 | 完了 / 全 |
|---|---|
| T1 足場 | 5 / 5 |
| T2 データセット I/O | 5 / 5 |
| T3 テスト基盤 | 2 / 3 |
| T4 Stage1 Prompts | 4 / 4 |
| T5 Stage2 Masks | 5 / 5 |
| T6 Stage3 Inpaint | 4 / 4 |
| T7 Stage4 Assemble | 3 / 3 |
| T8 Orchestrator/CLI | 4 / 4 |
| T9 README/補助スクリプト | 4 / 4 |
| T10 受け入れ検証 | 5 / 9 (実データ/実モデル 4 件は手動検証待ち) |

---

## T1. 足場 (Foundation)

- [x] **T1-1**: `pyproject.toml` 作成
  - 完了条件: `pip install -e .` が成功。依存に `torch`, `diffusers>=0.30`, `transformers>=4.44`, `pyarrow`, `pandas`, `pydantic>=2`, `pyyaml`, `imageio[ffmpeg]`, `numpy`, `Pillow`, `rich`, `llama-cpp-python`, `scipy`, `tqdm`。dev 依存に `pytest`, `pytest-mock`, `ruff`, `mypy`。
- [x] **T1-2**: `.gitignore` / `.gitattributes` 作成
  - 完了条件: `models/`, `work/`, `*.gguf`, `*.pt`, `*.mp4`, `*.parquet` を除外。`* text=auto eol=lf` を強制。
- [x] **T1-3**: `configs/default.yaml` 作成
  - 完了条件: `input_dataset_root: ${LEROBOT_DATA_ROOT:-./data}` のように環境変数展開を活かしたデフォルト。リポジトリ相対パスのみ。`vram_profile: low` を既定。`configs/profile_low.yaml` `configs/profile_mid.yaml` `configs/profile_high.yaml` の差分例も用意。
- [x] **T1-4**: `src/lerobot_augment/{__init__.py, __main__.py, cli.py, config.py}` スケルトン
  - 完了条件: `python -m lerobot_augment --help` が `prompts|masks|inpaint|assemble|run` を表示。
- [x] **T1-5**: `src/lerobot_augment/utils/{logging.py, seed.py, paths.py}` 実装
  - 完了条件: `repo_root()` がリポジトリルートを返す pytest が PASS。`expand()` が環境変数展開と相対解決を行う pytest が PASS。

---

## T2. データセット I/O

- [x] **T2-1**: `dataset/lerobot_v2.py` Reader 実装
  - 完了条件: `info.json`, `episodes.jsonl`, `tasks.jsonl` を読み、`episodes()`, `cameras()`, `video_path()`, `parquet_path()` が動く。
- [x] **T2-2**: `dataset/parquet_io.py` 実装
  - 完了条件: `read_episode_parquet()` と `write_with_remapped_indices()` が動き、index 列のみが書き換わる。
- [x] **T2-3**: `dataset/video_io.py` 実装
  - 完了条件: `read_video_frames()`, `read_video_meta()`, `write_video_frames()` が `imageio[ffmpeg]` で動作。round-trip テスト PASS。
- [x] **T2-4**: `dataset/lerobot_v2.py` Writer 実装
  - 完了条件: `init_from()` で元データを完全コピー。`append_augmented()` で拡張行を追加。`finalize()` が `info.json` の totals を物理ファイルから再計算して書く。
- [x] **T2-5**: `scripts/inspect_dataset.py` 実装
  - 完了条件: `--root` 指定で info / episode 数 / カメラ一覧 / 最初の parquet 特徴量を表示。

---

## T3. テスト基盤

- [x] **T3-1**: `tests/conftest.py` で合成データ fixture を提供
  - 完了条件: 1 episode, 5 frame, 64×64 画像, ダミー `state`/`action` 列を持つ最小 LeRobot v2 ディレクトリを `tmp_path` 配下に作る fixture。
- [ ] **T3-2**: `tests/test_config.py` 実装
  - 完了条件: 環境変数展開・相対解決・必須項目欠落エラーをカバー。
- [x] **T3-3**: `tests/test_lerobot_v2_io.py` 実装
  - 完了条件: 合成データを Writer で `init_from` → `append_augmented` → `finalize` し、Reader で読み戻して `episode_index` と `task_index` 以外が一致することを確認。AC-04 を担保。

---

## T4. Stage1 (Prompts)

- [x] **T4-1**: `prompts/qwen_llamacpp.py` 実装 + Protocol 定義
  - 完了条件: `PromptGenerator` Protocol と `QwenLlamaCppPromptGenerator` 実装。`generate()` が JSON で `Prompt` 配列を返す。
- [x] **T4-2**: フォールバックテンプレート実装
  - 完了条件: LLM 出力が JSON でない場合に固定プロンプト集 (kraft brown / red plastic / blue ceramic / wood / metal 等) を返す。
- [x] **T4-3**: `pipeline/stage_prompts.py` 実装
  - 完了条件: `prompts.json` を `work_dir` に書く。既存ならスキップ (`--force` で上書き)。
- [x] **T4-4**: `tests/` で `FakePromptGenerator` を使った Stage1 ユニットテスト
  - 完了条件: モデル無しで Stage1 の出力 JSON が valid。

---

## T5. Stage2 (Masks)

- [x] **T5-1**: `segmentation/grounding_dino.py` 実装 + Protocol
  - 完了条件: `IDEA-Research/grounding-dino-tiny` を transformers でロード、`detect()` が bbox を返す。
- [x] **T5-2**: `segmentation/sam2_tracker.py` 実装 + Protocol
  - 完了条件: `build_sam2_video_predictor` で初期化、`track()` が `(T, H, W)` bool を返す。
- [x] **T5-3**: `pipeline/stage_masks.py` 実装
  - 完了条件: ep × camera を回し、`work/masks/<ep>/<cam>/frame_NNNNNN.png` を書く。
- [x] **T5-4**: 失敗ハンドリング (`skipped.jsonl`)
  - 完了条件: bbox 未検出 / 空マスク率超過の ep は `work/skipped.jsonl` に追記。Stage3/4 から除外。AC-06 を担保。
- [x] **T5-5**: Fake 注入での Stage2 ユニットテスト
  - 完了条件: ダミー bbox/mask を返す Fake で stage_masks がディレクトリ構造を作る。

---

## T6. Stage3 (Inpaint)

- [x] **T6-1**: `inpainting/sd2_inpaint.py` 実装 + Protocol
  - 完了条件: `SDInpainter` (SD1.5/SD2 共通) が fp16 + attention/vae slicing + 必要に応じ `enable_model_cpu_offload()` でロード、`inpaint()` が numpy uint8 RGB を返す。`__exit__` でモデル解放。OOM 時の自動降格 (slicing 強制 ON → cpu_offload 強制 → frame skip) を含む。
- [x] **T6-2**: マスク erosion ユーティリティ
  - 完了条件: scipy `binary_erosion` で `erode_px` 適用。
- [x] **T6-3**: `pipeline/stage_inpaint.py` 実装
  - 完了条件: ep × prompt × camera で per-frame inpainting。固定 seed (`base_seed + episode_index*1000 + prompt_id`)。`work/inpainted_videos/<ep>/<prompt>/<cam>.mp4` を書く。元動画と同じ fps/size/フレーム数で出力 (AC-05)。
- [x] **T6-4**: Fake 注入での Stage3 ユニットテスト
  - 完了条件: ダミー Inpainter (恒等関数) で mp4 が書かれる。

---

## T7. Stage4 (Assemble)

- [x] **T7-1**: `pipeline/stage_assemble.py` 実装
  - 完了条件: Writer で出力先を `init_from` → 拡張 ep を `append_augmented` → `finalize`。`skipped.jsonl` の ep は除外。
- [x] **T7-2**: 拡張タスク文の生成
  - 完了条件: 元 task 文 + プロンプト label を組み合わせ (例: `"pick up the kraft_brown_paper_cup"` 等) を `tasks.jsonl` に追加。重複は `task_index` を再利用。
- [x] **T7-3**: 整合性チェック
  - 完了条件: `finalize()` 後、Reader で再読み込みし、`total_episodes`, `total_frames`, `total_videos`, `total_tasks` が物理ファイルと一致 (AC-02, AC-03)。

---

## T8. Orchestrator / CLI

- [x] **T8-1**: `pipeline/orchestrator.py` 実装
  - 完了条件: `run_all()` が Stage1→4 を順実行。各ステージ前後にモデル lifecycle 管理。
- [x] **T8-2**: `state.json` による再開
  - 完了条件: 各ステージ完了単位を `work/state.json` に記録。再実行時に既完了は skip。`--force` で無視 (AC-07)。
- [x] **T8-3**: CLI 配線 (`cli.py`)
  - 完了条件: `prompts|masks|inpaint|assemble|run` の 5 サブコマンドが動く。`--config` 必須、`--force`, `--log-level` 任意。
- [x] **T8-4**: スモーク E2E テスト (`tests/test_smoke_pipeline.py`)
  - 完了条件: 合成データ + Fake モデル群で `run_all()` が成功。出力データセットを Reader で再読込して整合性 OK (AC-08)。

---

## T9. README / 補助スクリプト

- [x] **T9-1**: `README.md` 作成
  - 完了条件: 概要 / セットアップ手順 (Ubuntu と Windows 双方、uv と pip 双方、CUDA 12.x 注意点) / 使い方 / 検証手順 (`pytest -m "not slow"`) を記載 (AC-15, AC-16)。
- [x] **T9-2**: `scripts/download_models.py` 実装
  - 完了条件: `--dest models/` で Qwen GGUF, GroundingDINO, SAM2 ckpt, SD2-inpainting を取得。`--check` で存在確認のみ (AC-09)。
- [x] **T9-3**: README にトラブルシューティング (SAM2 install, llama-cpp-python CUDA wheel)
  - 完了条件: design.md §7 のリスク項目を README にユーザ視点で記述。
- [x] **T9-4**: ライセンス記述
  - 完了条件: 本リポのライセンス (例: Apache-2.0) を `LICENSE` ファイルとして配置。`README` に各モデルのライセンス注意を記載。

---

## T10. 受け入れ検証 (Acceptance)

- [x] **T10-1**: `pytest -m "not slow"` 全 PASS (AC-08, AC-11) — 87 passed, 1 skipped (~21s)
- [x] **T10-2**: `ruff check . && ruff format --check .` 全 PASS (AC-12)
- [x] **T10-3**: 個人絶対パス grep が 0 件 (AC-13) — `.venv/` 配下を除き 0 件確認
  - コマンド例: `rg -n -i "C:\\\\Users\\\\|/home/[a-z]+/" -g '!work/' -g '!models/' -g '!.git/' -g '!.venv/'`
- [x] **T10-4**: `configs/default.yaml` のパスが全て相対 / 環境変数展開のみ (AC-14) — 確認済
- [ ] **T10-5**: 実データ小規模実行 (`range.max_episodes=1, num_prompts=1`) で `python -m lerobot_augment run` が完走 (AC-01)
  - **未検証**: ユーザのローカル LeRobot v2 データセットと実モデル (Qwen GGUF / SAM2 / SD inpainting) のダウンロードが必要。手順は README に記載済み。
- [x] **T10-6**: 出力を `inspect_dataset.py` で検証し AC-02, AC-03 を満たす — 合成データで `tests/test_stage_assemble.py::test_assemble_creates_augmented_dataset` で確認 (totals 一致 + 全 ep に parquet+mp4 存在); inspect スクリプト動作も確認済
- [ ] **T10-7**: `vram_profile=low` で 6GB VRAM 環境の小規模実行が完走 (AC-17)
  - **未検証**: 実モデルダウンロード後に手動実行が必要。
- [x] **T10-8**: GPU 無し環境で `pytest -m "not slow"` が PASS (AC-18) — 全 Fake 注入で torch/diffusers 不要、87 件 PASS
- [ ] **T10-9**: 6GB VRAM 環境で `pytest -m slow` (実モデル最小構成) が PASS (AC-19)
  - **未検証**: 実モデル + GPU が必要。`@pytest.mark.slow` のテストは現状 1 件 (`test_stage_masks_real_wrapper_without_with_raises`) のみで torch/transformers が必要なためスキップ中。

---

## ステータス更新ルール

- 各タスク開始時に対応する Claude Code 内部 Task (TaskCreate で作成済) も `in_progress` に更新する。
- 完了時に `[ ]` → `[x]` を更新し、対応する Task を `completed` にする。
- 失敗・ブロッカーが発生した場合は当該タスクに `(BLOCKED: <理由>)` を併記し、解消条件を別タスクとして追加する。

---

## 推奨実行順

1. T1-1 〜 T1-5 (足場)
2. T3-1 (合成データ fixture が他テストの前提)
3. T2-1 〜 T2-5 + T3-2 + T3-3
4. T4 → T5 → T6 → T7 (ステージ実装、各々 Fake 注入テストで担保)
5. T8 (Orchestrator + CLI + E2E スモーク)
6. T9 (README, ダウンロードスクリプト)
7. T10 (受け入れ確認)
