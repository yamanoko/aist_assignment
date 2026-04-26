# 機能設計書 (Functional Design)

本書は `product-requirements.md` で定義した機能 F-01〜F-10 を、システム構成・データモデル・コンポーネント・処理フロー・I/F の観点から具体化する。

---

## 1. システム構成

### 1.1 全体構成図

```mermaid
graph TB
    subgraph Input
        DS_IN[LeRobot v2 Dataset<br/>meta + data + videos]
        CFG[configs/default.yaml]
    end

    subgraph "lerobot_augment (CLI)"
        ORCH[Orchestrator]
        S1[Stage1<br/>Prompt Generation]
        S2[Stage2<br/>Mask Generation]
        S3[Stage3<br/>Inpainting]
        S4[Stage4<br/>Dataset Assembly]
    end

    subgraph "Models (loaded sequentially)"
        QWEN[Qwen2.5-7B-Instruct<br/>GGUF Q4_K_M]
        GD[GroundingDINO]
        SAM[SAM2 video predictor]
        SD[SD2-inpainting fp16]
    end

    subgraph "Work Cache"
        P[prompts.json]
        M[masks/...png]
        IV[inpainted_videos/...mp4]
        SK[skipped.jsonl]
    end

    subgraph Output
        DS_OUT[Augmented LeRobot v2 Dataset<br/>= 元データ + 拡張エピソード]
    end

    DS_IN --> ORCH
    CFG --> ORCH
    ORCH --> S1 --> QWEN --> P
    ORCH --> S2
    S2 --> GD
    S2 --> SAM
    GD --> M
    SAM --> M
    S2 --> SK
    ORCH --> S3 --> SD --> IV
    ORCH --> S4
    DS_IN --> S4
    P --> S4
    IV --> S4
    SK --> S3
    SK --> S4
    S4 --> DS_OUT
```

### 1.2 ステージ間モデル lifecycle

12-16GB VRAM に収めるため、ステージ間で必ずモデルを解放する。

```
Stage1: [load Qwen]    -> generate -> [unload + empty_cache]
Stage2: [load GD+SAM2] -> per ep    -> [unload + empty_cache]
Stage3: [load SD2]     -> per ep×p  -> [unload + empty_cache]
Stage4: 純 I/O (モデル無し)
```

各ステージは `__enter__` / `__exit__` を持つ Context Manager として実装し、解放を強制する。

---

## 2. データモデル

### 2.1 LeRobot v2 ディレクトリレイアウト（入出力共通）

```
<root>/
  meta/
    info.json
    episodes.jsonl
    tasks.jsonl
    stats.json (任意)
  data/
    chunk-000/
      episode_000000.parquet
      ...
  videos/
    chunk-000/
      observation.images.<cam>/
        episode_000000.mp4
        ...
```

### 2.2 主要メタファイル

#### `meta/info.json` (抜粋)
```json
{
  "codebase_version": "v2.0",
  "robot_type": "...",
  "fps": 30,
  "total_episodes": N,
  "total_frames": F,
  "total_videos": V,
  "total_tasks": T,
  "chunks_size": 1000,
  "features": {
    "observation.state": {...},
    "action": {...},
    "observation.images.<cam>": {"dtype": "video", ...}
  }
}
```

#### `meta/episodes.jsonl`
```json
{"episode_index": 0, "tasks": ["pick up the white paper cup"], "length": 240}
{"episode_index": 1, "tasks": [...], "length": 312}
```

#### `meta/tasks.jsonl`
```json
{"task_index": 0, "task": "pick up the white paper cup"}
```

### 2.3 拡張データの ER 図

```mermaid
erDiagram
    INFO ||--o{ EPISODE : contains
    EPISODE ||--|{ FRAME : has
    EPISODE ||--|{ VIDEO_FILE : has
    EPISODE }o--|| TASK : references
    PROMPT ||--o{ AUGMENTED_EPISODE : "spawns N copies"
    EPISODE ||--o{ AUGMENTED_EPISODE : "is source of"
    AUGMENTED_EPISODE ||--|{ FRAME : "copies"
    AUGMENTED_EPISODE ||--|{ VIDEO_FILE : "inpainted"
    AUGMENTED_EPISODE }o--|| TASK : "augmented task"

    INFO {
        int total_episodes
        int total_frames
        int total_videos
        int total_tasks
        int fps
    }
    EPISODE { int episode_index PK; int length; int task_index FK }
    FRAME { int frame_index; float timestamp; vector observation_state; vector action }
    VIDEO_FILE { string camera; int episode_index FK; path mp4_path }
    TASK { int task_index PK; string task }
    PROMPT { int prompt_id PK; string positive; string negative; string label }
    AUGMENTED_EPISODE { int episode_index PK; int source_episode_index FK; int prompt_id FK; int task_index FK }
```

### 2.4 中間成果物 (`<work_dir>/`)

```
work/
  prompts.json                # Stage1 出力 (List[Prompt])
  masks/
    episode_000000/
      observation.images.cam_high/
        frame_000000.png      # 0/255 binary
        ...
  inpainted_videos/
    episode_000000/
      prompt_0/
        observation.images.cam_high.mp4
  skipped.jsonl               # {"episode_index": ..., "reason": "..."}
  state.json                  # 各ステージの完了状態
```

#### `prompts.json` スキーマ
```json
[
  {
    "prompt_id": 0,
    "label": "kraft_brown_paper_cup",
    "positive": "a brown kraft paper cup with subtle texture, same shape and size, sitting in the same position, photorealistic",
    "negative": "deformed, blurry, different shape, white",
    "source_object": "white paper cup",
    "seed_offset": 0
  }
]
```

#### `state.json` スキーマ
```json
{
  "stage1_prompts": "done",
  "stage2_masks": {"episode_000000": "done", "episode_000001": "skipped"},
  "stage3_inpaint": {"episode_000000:prompt_0": "done"},
  "stage4_assemble": "done"
}
```

---

## 3. コンポーネント設計

### 3.1 パッケージ階層

```
lerobot_augment/
  config.py                # AppConfig (pydantic)
  cli.py                   # argparse: prompts | masks | inpaint | assemble | run
  __main__.py              # python -m lerobot_augment
  dataset/
    lerobot_v2.py          # Reader / Writer / MetaUpdater
    parquet_io.py          # parquet 読み書き、index 列の付け替え
    video_io.py            # mp4 ↔ frames (imageio-ffmpeg)
  prompts/
    qwen_llamacpp.py       # PromptGenerator (llama-cpp-python)
  segmentation/
    grounding_dino.py      # GroundingDINOWrapper.detect(frame, text) -> bbox
    sam2_tracker.py        # SAM2VideoTracker.track(frames, init_bbox) -> mask seq
  inpainting/
    sd2_inpaint.py         # SD2Inpainter.inpaint(frame, mask, prompt, neg, seed) -> frame
  pipeline/
    stage_prompts.py
    stage_masks.py
    stage_inpaint.py
    stage_assemble.py
    orchestrator.py
  utils/
    logging.py
    seed.py
    paths.py               # 安全なパス結合・traversal 防止
```

### 3.2 主要クラス I/F

```python
# config.py
class AppConfig(BaseModel):
    input_dataset_root: Path
    output_dataset_root: Path
    work_dir: Path
    target_object_text: str = "white paper cup"
    num_prompts: int = 5
    seed: int = 42
    max_episodes: int | None = None
    cameras: list[str] | None = None
    models: ModelsConfig
    inpaint: InpaintConfig

# dataset/lerobot_v2.py
class LeRobotV2Reader:
    def __init__(self, root: Path) -> None
    @property
    def info(self) -> InfoMeta
    def episodes(self) -> Iterator[EpisodeMeta]
    def cameras(self) -> list[str]
    def video_path(self, episode_index: int, camera: str) -> Path
    def parquet_path(self, episode_index: int) -> Path

class LeRobotV2Writer:
    def __init__(self, root: Path) -> None
    def copy_from(self, src: LeRobotV2Reader) -> None       # 元データ完全コピー
    def append_episode(self, source_parquet: Path,
                       new_episode_index: int,
                       new_task_index: int,
                       camera_to_video_path: dict[str, Path]) -> None
    def finalize(self, info_updates: dict) -> None          # info.json / episodes / tasks 更新

# prompts/qwen_llamacpp.py
class PromptGenerator:
    def __init__(self, gguf_path: Path, n_ctx: int, n_gpu_layers: int) -> None
    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]
    def __enter__(self) / __exit__(self, ...)

# segmentation/grounding_dino.py
class GroundingDINOWrapper:
    def __init__(self, ckpt: Path, config: Path, device: str) -> None
    def detect(self, frame_rgb: np.ndarray, text: str,
               box_thr: float = 0.3, text_thr: float = 0.25) -> Bbox | None
    def __enter__/__exit__

# segmentation/sam2_tracker.py
class SAM2VideoTracker:
    def __init__(self, ckpt: Path, config: Path, device: str) -> None
    def track(self, frames: Sequence[np.ndarray], init_bbox: Bbox) -> np.ndarray  # (T, H, W) bool
    def __enter__/__exit__

# inpainting/sd2_inpaint.py
class SD2Inpainter:
    def __init__(self, model_id: str, device: str, dtype: torch.dtype = torch.float16) -> None
    def inpaint(self, frame_rgb: np.ndarray, mask: np.ndarray,
                prompt: str, negative_prompt: str,
                seed: int, num_inference_steps: int = 30,
                guidance_scale: float = 7.5) -> np.ndarray
    def __enter__/__exit__

# pipeline/orchestrator.py
class Orchestrator:
    def run_all(self) -> None
    def run_prompts(self) -> None
    def run_masks(self) -> None
    def run_inpaint(self) -> None
    def run_assemble(self) -> None
```

### 3.3 コンポーネント依存図

```mermaid
graph LR
    CLI --> ORCH[Orchestrator]
    ORCH --> CFG[AppConfig]
    ORCH --> S1P[stage_prompts]
    ORCH --> S2M[stage_masks]
    ORCH --> S3I[stage_inpaint]
    ORCH --> S4A[stage_assemble]

    S1P --> PG[PromptGenerator]
    S2M --> R[LeRobotV2Reader]
    S2M --> VIO[video_io]
    S2M --> GD[GroundingDINOWrapper]
    S2M --> SAM[SAM2VideoTracker]

    S3I --> R
    S3I --> VIO
    S3I --> SDI[SD2Inpainter]

    S4A --> R
    S4A --> W[LeRobotV2Writer]
    S4A --> PIO[parquet_io]
```

---

## 4. ユースケース

### 4.1 ユースケース図

```mermaid
graph LR
    U[研究者] -- 設定編集 --> CFGEDIT[(configs/default.yaml)]
    U -- run --> CLI
    U -- prompts のみ --> CLI
    U -- masks のみ --> CLI
    U -- inpaint のみ --> CLI
    U -- assemble のみ --> CLI
    CLI -- 実行 --> ORCH
    U -- 検査 --> INSPECT[scripts/inspect_dataset.py]
```

### 4.2 主要シーケンス: `run` 一括実行

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as cli
    participant O as Orchestrator
    participant Q as Qwen (Stage1)
    participant GS as GD+SAM2 (Stage2)
    participant SD as SD2 (Stage3)
    participant W as Writer (Stage4)

    U->>CLI: python -m lerobot_augment run --config ...
    CLI->>O: load AppConfig & dispatch
    O->>Q: enter
    Q->>Q: generate N prompts
    Q-->>O: prompts.json
    O->>Q: exit (unload + empty_cache)

    loop episodes (max_episodes 件)
      O->>GS: enter (lazy: 初回のみ)
      GS->>GS: GD.detect on frame0
      GS->>GS: SAM2.track on all frames
      GS-->>O: masks/<ep>/<cam>/*.png or skip
    end
    O->>GS: exit

    loop episode × prompt (skip 除外)
      O->>SD: enter (lazy: 初回のみ)
      SD->>SD: per-frame inpaint with fixed seed
      SD-->>O: inpainted_videos/<ep>/<prompt>/<cam>.mp4
    end
    O->>SD: exit

    O->>W: copy_from(input)
    O->>W: append_episode(...) for each (ep, prompt)
    O->>W: finalize(info_updates)
    W-->>U: 出力データセット完成
```

---

## 5. 画面遷移図 / ワイヤフレーム

本ツールは CLI のみで GUI を持たないため、画面遷移は無い。CLI のサブコマンド遷移は以下の通り。

```
$ python -m lerobot_augment --help
$ python -m lerobot_augment run      --config configs/default.yaml
$ python -m lerobot_augment prompts  --config ... [--force]
$ python -m lerobot_augment masks    --config ... [--episode 0] [--force]
$ python -m lerobot_augment inpaint  --config ... [--episode 0] [--prompt 0] [--force]
$ python -m lerobot_augment assemble --config ...
$ python scripts/inspect_dataset.py --root <dataset_path>
```

各サブコマンドは config の `state.json` を参照し、`--force` が無ければ既完了の単位を skip する。

---

## 6. API 設計（将来のバックエンド連携用）

本 MVP では HTTP API は提供しない（オフラインバッチ処理ツール）。将来的に分散実行・Web UI 化する場合に備え、`Orchestrator` の各メソッドは副作用を `work_dir` と `output_dataset_root` に閉じ込め、入力は `AppConfig` だけに依存させる純粋関数的設計を取る。

---

## 7. エラーハンドリング設計

| 発生箇所 | 想定エラー | 対応 |
|---|---|---|
| Stage1 | LLM が JSON で返さない | retry (最大 3 回) → 失敗時はテンプレートからフォールバックプロンプトを生成し WARN ログ |
| Stage2 (GD) | 対象テキストで bbox が検出されない | エピソードを `skipped.jsonl` に記録し次へ |
| Stage2 (SAM2) | マスクが途中で空になる | (a) 空マスク率が閾値超ならエピソード skip / (b) それ以下なら直前の有効マスクで穴埋めしつつ WARN |
| Stage3 (SD) | OOM | バッチサイズ 1 にダウン、attention slicing を強制有効化、再試行 |
| Stage3 (SD) | フレーム生成失敗 | 当該フレームは元フレームをそのまま採用し WARN |
| Stage4 | 拡張エピソードに対応する parquet/video が欠落 | エラー停止（データ整合性が壊れるため） |
| 全般 | キャンセル (Ctrl-C) | `state.json` を最後の完了単位まで保存し終了 |

---

## 8. 機能と要件のトレーサビリティ

| 要件 (PRD) | 実装コンポーネント |
|---|---|
| F-01 | `dataset/lerobot_v2.py` の Reader |
| F-02 | `prompts/qwen_llamacpp.py` + `pipeline/stage_prompts.py` |
| F-03 | `segmentation/grounding_dino.py` |
| F-04 | `segmentation/sam2_tracker.py` |
| F-05 | `inpainting/sd2_inpaint.py` |
| F-06 | `dataset/video_io.py` |
| F-07 | `dataset/lerobot_v2.py` の Writer + `pipeline/stage_assemble.py` |
| F-08 | `pipeline/orchestrator.py` の state.json チェック |
| F-09 | `pipeline/stage_masks.py` の skipped.jsonl 記録 |
| F-10 | `cli.py` |
