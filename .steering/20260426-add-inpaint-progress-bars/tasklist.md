# タスクリスト: stage_inpaint への進捗バー追加

## 進捗ステータス凡例
- [ ] 未着手
- [x] 完了

## タスク

### T-1. import の追加
- [ ] `src/lerobot_augment/pipeline/stage_inpaint.py` の既存 import 群（`from PIL import Image` の直後）に `from tqdm.auto import tqdm` を追加する。
- **完了条件**: モジュールが import エラーなく読み込めること。

### T-2. フレーム単位の内側バーを追加
- [ ] `_process_job(...)` のフレームループ（`stage_inpaint.py:136` 付近）を以下に置き換える:
  ```python
  edited_frames: list[np.ndarray] = []
  frame_iter = tqdm(
      zip(frames, masks, strict=True),
      total=len(frames),
      desc=f"ep{job.episode_index:06d}/p{job.prompt_id:03d}/{job.camera}",
      unit="frame",
      leave=False,
  )
  for frame, raw_mask in frame_iter:
      ...
  ```
- **完了条件**:
  - 1 ジョブ内のフレーム処理進捗がバー表示される。
  - ジョブ完了時にバーが消える（`leave=False` の効果）。
  - 既存のスキップロジック（`if not eroded.any(): edited_frames.append(frame); continue`）はそのまま動作する。

### T-3. ジョブ単位の外側バーを追加
- [ ] `run(...)` のジョブループ（`stage_inpaint.py:223` 付近）を以下に置き換える:
  ```python
  for job in tqdm(jobs, desc="stage_inpaint jobs", unit="job"):
      ...
  ```
- **完了条件**:
  - 全ジョブ件数に対する進捗・経過時間・推定残り時間が表示される。
  - キャッシュ済みスキップ・プロンプト未一致スキップでもジョブバーが正しく進む（AC-3）。

### T-4. 既存ログ・戻り値の挙動が変わっていないことを確認
- [ ] `logger.info("stage_inpaint_done", ...)` / `logger.warning("stage_inpaint_skipped", ...)` の呼び出しと引数を変更していないこと。
- [ ] `run(...)` の戻り値型 `list[InpaintJobResult]` と各要素の生成順序を変更していないこと。
- **完了条件**: AC-5 を満たす。

### T-5. テスト実行
- [ ] `pytest tests/test_stage_inpaint.py` を実行し、全テストがパスすることを確認。
- [ ] 関連テスト `pytest tests/test_stage_assemble.py`（`stage_inpaint` 出力に依存する場合）も実行。
- **完了条件**: AC-6 を満たす（既存テスト全てグリーン）。

### T-6. 静的チェック
- [ ] リンタ・型チェックが構成されている場合は実行（`ruff` / `mypy` など、プロジェクトの設定に従う）。
- **完了条件**: 新規 warning/error が増えていないこと。

### T-7. 動作確認（任意・余力があれば）
- [ ] 小規模設定で `stage_inpaint.run(...)` を呼び、ジョブバーとフレームバーがネストして表示されることを目視確認。
- **完了条件**: AC-1, AC-2, AC-4 を体感的に満たす。

## 完了の定義

- T-1〜T-6 がすべて完了。
- `requirements.md` の AC-1〜AC-6 をすべて満たす。
- `src/lerobot_augment/pipeline/stage_inpaint.py` 以外のファイル（テスト・ドキュメント含む）に変更が発生していない。
