# 設計: stage_inpaint への進捗バー追加

## 実装アプローチ

`tqdm.auto.tqdm` を `src/lerobot_augment/pipeline/stage_inpaint.py` の以下 2 箇所に挿入する。

1. **ジョブ単位（外側バー）**: `run(...)` 内の `for job in jobs:` ループ（`stage_inpaint.py:223`）。
2. **フレーム単位（内側バー）**: `_process_job(...)` 内の `for frame, raw_mask in zip(frames, masks, strict=True):` ループ（`stage_inpaint.py:136`）。ジョブ完了で消えるよう `leave=False` を指定。

`tqdm` は既に `pyproject.toml` の依存に含まれているため新規追加は不要。`tqdm.auto` を使うことで、IPython/Jupyter 環境ではノートブック向けバー、それ以外ではターミナル向けバーが自動選択される。

## 変更するコンポーネント

### `src/lerobot_augment/pipeline/stage_inpaint.py`

#### import 追加
```python
from tqdm.auto import tqdm
```

#### `_process_job` のフレームループ
変更前:
```python
edited_frames: list[np.ndarray] = []
for frame, raw_mask in zip(frames, masks, strict=True):
    ...
```
変更後:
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

- `total=len(frames)`: `zip` は長さを持たないため明示。
- `desc`: 現在処理中のジョブを識別できる短い文字列。
- `leave=False`: ジョブ完了時にバーを消し、外側のジョブバーだけが残るようにする。
- ネスト時の表示崩れを避けるため `tqdm.auto` のデフォルト挙動に任せる（`position` は指定しない）。

#### `run` のジョブループ
変更前:
```python
jobs = plan_jobs(reader, cfg, prompts)
results: list[InpaintJobResult] = []

for job in jobs:
    out_path = video_destination(cfg, job.episode_index, job.prompt_id, job.camera)
    if out_path.is_file() and not force:
        ...
        continue
    ...
```
変更後:
```python
jobs = plan_jobs(reader, cfg, prompts)
results: list[InpaintJobResult] = []

for job in tqdm(jobs, desc="stage_inpaint jobs", unit="job"):
    out_path = video_destination(cfg, job.episode_index, job.prompt_id, job.camera)
    if out_path.is_file() and not force:
        ...
        continue
    ...
```

- キャッシュスキップやプロンプト未一致のスキップでも `continue` の前に外側ループの 1 イテレーションは消費されるため、ジョブバーは正しく進む（AC-3 を満たす）。

## データ構造の変更

なし。既存の `InpaintJob` / `InpaintJobResult` をそのまま用いる。

## 影響範囲の分析

### コードへの影響
- 変更ファイル: `src/lerobot_augment/pipeline/stage_inpaint.py` のみ。
- 公開 API（`run`, `plan_jobs`, `video_destination` など）のシグネチャ・戻り値に変更なし。
- ロガー出力（`stage_inpaint_done` / `stage_inpaint_skipped`）の挙動変更なし。

### テストへの影響
- `tests/test_stage_inpaint.py`: tqdm はイテラブルを透過的にラップするだけで実行結果は変わらないため、現行テストは追加変更なしで通るはず。
- tqdm の出力は標準エラーへ書かれ、pytest の標準キャプチャでも `assert` 対象外なので副作用なし。

### ドキュメントへの影響
- `docs/` 配下の永続的ドキュメントは「進捗バーの有無」までは規定していないため更新不要。
- 本タスクの記録は `.steering/20260426-add-inpaint-progress-bars/` に閉じる。

## ネスト表示の考慮

`tqdm.auto` のデフォルト挙動では、内側 `tqdm(..., leave=False)` がジョブ完了で消え、外側のジョブバーが 1 行で表示され続ける。`position` を明示すると非 TTY 環境で乱れることがあるため指定しない。

非 TTY 環境（CI ログへのリダイレクト等）では、tqdm が自動的に更新頻度を抑え、バーではなく定期的なステータス行を出力する。これは AC-1〜AC-4 と矛盾しない。

## リスクと緩和

- **R-1**: tqdm のネスト表示が一部の Windows ターミナルで重なって表示される可能性。
  - 緩和: 内側 `leave=False` でジョブ完了時にクリアするため、定常状態では外側 1 行＋内側 1 行のみ。Windows でも `tqdm.auto` の既定挙動でハンドルされる。
- **R-2**: pytest 実行時に進捗バーの出力で標準エラーが汚れる懸念。
  - 緩和: pytest は既定で標準エラーをキャプチャするため、テスト出力に混入しない。`-s` 付きで走らせた場合のみ表示されるが、実害はない。
