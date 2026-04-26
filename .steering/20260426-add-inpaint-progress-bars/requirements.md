# 要求内容: stage_inpaint への進捗バー追加

## 背景

現在の `stage_inpaint`（`src/lerobot_augment/pipeline/stage_inpaint.py`）はジョブ完了時のロガー出力（`stage_inpaint_done` / `stage_inpaint_skipped`）しか可視化されておらず、コマンドラインで実行している間「全体の進捗」「1ジョブ内のフレーム単位の進捗」が分からない。

特にインペイントは 1 フレームあたり数百ms〜数秒オーダーの推論を伴うため、ユーザーが「いまどこまで進んだか」「あとどれくらい掛かるか」を確認できる手段が必要。

また、Diffusers パイプライン側の進捗バーは `src/lerobot_augment/inpainting/sd2_inpaint.py:91` で `pipe.set_progress_bar_config(disable=True)` により無効化されているため、追加の表示は stage 側で行う必要がある。

## ユーザーストーリー

- **US-1**: 開発者として、`stage_inpaint` を CLI 実行したときに、全ジョブ（episode × prompt × camera）のうち何件目を処理しているかをコマンドライン上の進捗バーで把握したい。
- **US-2**: 開発者として、1 つのジョブ内のフレーム単位の処理進捗もコマンドライン上の進捗バーで把握したい（特に長尺エピソードで停止していないことを確認したい）。

## 受け入れ条件

- AC-1: `stage_inpaint.run(...)` を呼ぶとジョブ単位の進捗バーが標準エラー（tqdm のデフォルト出力）に表示され、合計件数と現在件数・経過時間・推定残り時間が確認できる。
- AC-2: 各ジョブ内でフレーム単位の進捗バーがネスト表示され、ジョブが終わったら自動的に消える（`leave=False` 相当）。
- AC-3: キャッシュ済み（`out_path.is_file() and not force`）でスキップされるジョブも、ジョブ単位バーのカウントが進む（無視されない）。
- AC-4: Stage 2 で skip されたフレームや、`mask_count_mismatch` などで skip されたジョブでも、進捗バーが破綻せずに最後まで進む。
- AC-5: 既存ログ（`logger.info("stage_inpaint_done", ...)` / `logger.warning("stage_inpaint_skipped", ...)`）の出力内容と挙動は変えない。
- AC-6: 既存テスト（`tests/test_stage_inpaint.py` 等）が引き続き全てパスする。

## 制約事項

- **C-1**: 依存関係 `tqdm>=4.66` は既に `pyproject.toml` で導入済みのため、新規依存追加は行わない。
- **C-2**: Diffusers パイプライン内蔵の進捗バー無効化（`sd2_inpaint.py:91`）は本タスクでは変更しない（推論ステップごとのバーが二重・三重にネストすると視認性が落ちるため）。
- **C-3**: `stage_inpaint.py` 以外のステージ（`stage_prompts` / `stage_masks` / `stage_assemble`）への進捗バー追加は本タスクの対象外（必要なら別タスクで扱う）。
- **C-4**: 進捗バーの ON/OFF 切り替え用の設定追加は本タスクではスコープ外（将来必要になれば別タスク）。tqdm が TTY 以外（ファイル等にリダイレクトされた状況）で過剰出力にならないよう、tqdm 既定挙動（非 TTY では更新頻度が抑制される）に従う。

## 対象外

- Stage 2/4 などその他ステージへの進捗バー追加
- 進捗バーのスタイル設定や verbose フラグの新設
- ログレベル・ログフォーマットの変更
