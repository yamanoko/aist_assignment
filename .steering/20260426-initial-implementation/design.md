# 初回実装設計 (Initial Implementation Design)

作業: **20260426-initial-implementation**
作成日: 2026-04-26

本書は `requirements.md` を実装するための設計を定義する。`docs/functional-design.md` `docs/architecture.md` `docs/repository-structure.md` の内容を本作業のスコープに合わせて具体化する。

---

## 1. 実装アプローチ

### 1.1 全体方針

- **段階的に動かしながら積む**: 各ステージは独立に動くようにし、上から順に「今動かない」状態を最小化する。
- **モデル系は Protocol で抽象化**: テストで Fake 実装に差し替え可能にし、CI / 別マシンでもモデル無しで pytest が通るようにする。
- **ステージ間 I/O は中間ファイル**: メモリ上での受け渡しは禁止。`work_dir` 配下にファイルとして書き、再開可能性を担保。
- **設定は単一 YAML + pydantic**: コードに設定リテラルを散らさない。
- **クロスプラットフォーム前提**: `pathlib.Path` 徹底。`imageio[ffmpeg]` 同梱版で動画 I/O を OS 中立化。デフォルトパスはリポジトリ相対。

### 1.2 実装順序

1. 足場 (pyproject / config / cli / utils)
2. データセット I/O (Reader / Writer / video_io / parquet_io) + `inspect_dataset.py`
3. テスト基盤 (conftest, 合成データ fixture, test_lerobot_v2_io)
4. Stage1 (Prompts) + Fake 注入
5. Stage2 (Masks) + Fake 注入
6. Stage3 (Inpaint) + Fake 注入
7. Stage4 (Assemble)
8. Orchestrator + state.json + skipped.jsonl
9. CLI 配線
10. README + download_models.py

各ステップの完了条件は `tasklist.md` で詳細化する。

---

## 2. 変更するコンポーネント

本作業はゼロからの新規追加のため、すべて「新規作成」となる。`docs/repository-structure.md` の構成に従う。

### 2.1 新規ファイル一覧

```
README.md
pyproject.toml
.gitignore
.gitattributes                        # 改行 LF 強制
configs/default.yaml
src/lerobot_augment/__init__.py
src/lerobot_augment/__main__.py
src/lerobot_augment/cli.py
src/lerobot_augment/config.py
src/lerobot_augment/dataset/__init__.py
src/lerobot_augment/dataset/lerobot_v2.py
src/lerobot_augment/dataset/parquet_io.py
src/lerobot_augment/dataset/video_io.py
src/lerobot_augment/prompts/__init__.py
src/lerobot_augment/prompts/qwen_llamacpp.py
src/lerobot_augment/segmentation/__init__.py
src/lerobot_augment/segmentation/grounding_dino.py
src/lerobot_augment/segmentation/sam2_tracker.py
src/lerobot_augment/inpainting/__init__.py
src/lerobot_augment/inpainting/sd2_inpaint.py
src/lerobot_augment/pipeline/__init__.py
src/lerobot_augment/pipeline/stage_prompts.py
src/lerobot_augment/pipeline/stage_masks.py
src/lerobot_augment/pipeline/stage_inpaint.py
src/lerobot_augment/pipeline/stage_assemble.py
src/lerobot_augment/pipeline/orchestrator.py
src/lerobot_augment/utils/__init__.py
src/lerobot_augment/utils/logging.py
src/lerobot_augment/utils/seed.py
src/lerobot_augment/utils/paths.py
scripts/download_models.py
scripts/inspect_dataset.py
tests/__init__.py
tests/conftest.py
tests/test_config.py
tests/test_lerobot_v2_io.py
tests/test_smoke_pipeline.py
```

---

## 3. 主要モジュール設計詳細

### 3.1 `config.py` (AppConfig)

```python
class VramProfile(str, Enum):
    LOW = "low"      # ~6GB
    MID = "mid"      # 12-16GB
    HIGH = "high"    # 24GB+

class QwenConfig(BaseModel):
    gguf_path: Path                              # プロファイルごとに既定が違う
    n_ctx: int = 4096
    n_gpu_layers: int = -1                       # -1=全層 GPU, 0=CPU only

class SegConfig(BaseModel):
    grounding_dino_id: str = "IDEA-Research/grounding-dino-tiny"
    sam2_ckpt: Path                              # tiny / base_plus / large
    sam2_config: str                             # ckpt と整合
    box_thr: float = 0.30
    text_thr: float = 0.25
    sam2_chunk_frames: int = 32                  # 低VRAMで小さく分割

class InpaintConfig(BaseModel):
    model_id: str                                # SD1.5 / SD2 inpainting
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    erode_px: int = 3
    resolution: int = 512                        # SD1.5 ネイティブ
    enable_attention_slicing: bool = True
    enable_vae_slicing: bool = True
    enable_vae_tiling: bool = False
    enable_model_cpu_offload: bool = False       # low プロファイルで True
    enable_xformers: bool = False                # 利用可なら ON

class ModelsConfig(BaseModel):
    model_dir: Path = Path("models")
    qwen: QwenConfig
    seg: SegConfig

class StageRangeConfig(BaseModel):
    max_episodes: int | None = None
    cameras: list[str] | None = None

class AppConfig(BaseModel):
    input_dataset_root: Path                     # 必須
    output_dataset_root: Path                    # 必須
    work_dir: Path = Path("work")
    target_object_text: str = "white paper cup"
    num_prompts: int = 5
    seed: int = 42
    vram_profile: VramProfile = VramProfile.LOW  # 既定は安全側 (6GB)
    range: StageRangeConfig = StageRangeConfig()
    models: ModelsConfig | None = None           # None なら vram_profile からデフォルト生成
    inpaint: InpaintConfig | None = None         # 同上
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _apply_profile_defaults(self) -> "AppConfig":
        # vram_profile から models / inpaint の既定を生成
        # YAML で個別フィールド override 可
        ...

    @model_validator(mode="after")
    def _resolve_paths(self) -> "AppConfig":
        # 環境変数展開 → リポジトリルート相対解決 → resolve()
        ...
```

#### プロファイル既定 (一覧)

| 項目 | low (~6GB) | mid (~14GB) | high (24GB+) |
|---|---|---|---|
| `qwen.gguf_path` | `models/llm/qwen2.5-3b-instruct-q4_k_m.gguf` | `models/llm/qwen2.5-7b-instruct-q4_k_m.gguf` | `models/llm/qwen2.5-7b-instruct-q5_k_m.gguf` |
| `qwen.n_gpu_layers` | 0 (CPU) | -1 | -1 |
| `seg.sam2_ckpt` | `models/sam2/sam2.1_hiera_tiny.pt` | `..._base_plus.pt` | `..._large.pt` |
| `seg.sam2_config` | `configs/sam2.1/sam2.1_hiera_t.yaml` | `..._b+.yaml` | `..._l.yaml` |
| `seg.sam2_chunk_frames` | 16 | 32 | 64 |
| `inpaint.model_id` | `runwayml/stable-diffusion-inpainting` | `stabilityai/stable-diffusion-2-inpainting` | `stabilityai/stable-diffusion-2-inpainting` |
| `inpaint.resolution` | 512 | 512 | 768 |
| `inpaint.num_inference_steps` | 20 | 30 | 30 |
| `inpaint.enable_attention_slicing` | True | True | False |
| `inpaint.enable_vae_slicing` | True | True | False |
| `inpaint.enable_model_cpu_offload` | True | False | False |
| 期待 VRAM ピーク | ~4.5GB | ~10GB | ~18GB |

設計判断:
- すべての Path フィールドは **環境変数展開 (`os.path.expandvars`) → 相対は repo_root 基準で解決 → resolve()** の順で正規化。
- `input_dataset_root` と `output_dataset_root` は必須 (デフォルト無し)。これにより config を空のまま実行する事故を防ぐ。
- `model_dir` などのデフォルトは **リポジトリ相対** で、移植時に編集不要。

### 3.2 `utils/paths.py`

- `repo_root() -> Path`: `__file__` の親を辿り `pyproject.toml` を持つディレクトリを返す。
- `expand(p: Path | str) -> Path`: 環境変数展開 → 相対は repo_root 基準で解決 → `resolve()`。
- `safe_under(child: Path, parents: Iterable[Path]) -> bool`: `is_relative_to` で許可ベース外を弾く。
- `episode_filename(episode_index: int, ext: str) -> str`: `episode_NNNNNN.<ext>` を返す (zero-pad 6 桁)。
- `chunk_dir(episode_index: int, chunk_size: int) -> str`: `chunk-NNN` を返す。

### 3.3 `dataset/lerobot_v2.py`

```python
@dataclass(frozen=True, slots=True)
class InfoMeta:
    codebase_version: str
    fps: int
    chunks_size: int
    total_episodes: int
    total_frames: int
    total_videos: int
    total_tasks: int
    features: dict[str, dict]    # raw

@dataclass(frozen=True, slots=True)
class EpisodeMeta:
    episode_index: int
    tasks: list[str]
    length: int

@dataclass(frozen=True, slots=True)
class TaskMeta:
    task_index: int
    task: str

class LeRobotV2Reader:
    def __init__(self, root: Path) -> None
    @cached_property
    def info(self) -> InfoMeta
    @cached_property
    def tasks(self) -> dict[int, TaskMeta]
    def episodes(self) -> Iterator[EpisodeMeta]            # episodes.jsonl 順
    def cameras(self) -> list[str]                         # info.features から抽出
    def video_path(self, episode_index: int, camera: str) -> Path
    def parquet_path(self, episode_index: int) -> Path

class LeRobotV2Writer:
    def __init__(self, root: Path) -> None
    def init_from(self, src: LeRobotV2Reader) -> None      # ディレクトリ作成 + meta コピー + data/videos コピー
    def append_augmented(
        self,
        source_episode: EpisodeMeta,
        new_episode_index: int,
        new_task: str,
        camera_to_video_path: dict[str, Path],
        source_parquet: Path,
    ) -> None
    def finalize(self) -> None                             # info.json の totals を再計算して書き出す
```

設計判断:
- Writer は `init_from` で **元データを完全コピー** してから `append_augmented` を呼ぶ。元データセットには触らない。
- `finalize` で `total_episodes` / `total_frames` / `total_videos` / `total_tasks` を **物理ファイルから再計算** することで、append 漏れを検出できる (整合性チェック内蔵)。
- ファイルコピーは `shutil.copy2` (mtime 保持)。動画は新規生成、parquet は新 index でコピー＋index 列書き換え (`parquet_io`)。

### 3.4 `dataset/parquet_io.py`

- `read_episode_parquet(path) -> pa.Table`
- `write_with_remapped_indices(src_table, dst_path, *, episode_index, task_index) -> None`
  - `episode_index`, `task_index` 列を全行付け替え。`frame_index`, `timestamp`, `action`, `observation.state` は不変。

### 3.5 `dataset/video_io.py`

- `read_video_frames(path) -> Iterator[np.ndarray]`: `imageio.get_reader(path, plugin="ffmpeg")` で逐次読み (メモリ節約)。
- `read_video_meta(path) -> VideoMeta`: fps, size, nframes, codec を返す。
- `write_video_frames(path, frames: Iterable[np.ndarray], fps: float, codec="libx264", crf=18) -> None`: ffmpeg 同梱版で書き出し。
- 入力との fps / 解像度一致は呼び出し側 (Stage3) で担保。

### 3.6 `prompts/qwen_llamacpp.py`

```python
@dataclass(frozen=True, slots=True)
class Prompt:
    prompt_id: int
    label: str
    positive: str
    negative: str
    source_object: str

class PromptGenerator(Protocol):
    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]: ...

class QwenLlamaCppPromptGenerator:
    def __init__(self, gguf_path: Path, n_ctx: int = 4096, n_gpu_layers: int = -1) -> None
    def __enter__(self): ...
    def __exit__(self, *exc): ...
    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]
```

実装ポイント:
- システムプロンプトで「JSON 配列のみを返せ」と強制し、出力を `json.loads` で検証。失敗時は最大 3 回 retry。最終失敗時は `_fallback_prompts(target_object, num)` で固定テンプレートに切り替え (white→brown/red/blue/wood/ceramic 等)。
- seed は `llama_cpp.Llama(... seed=seed ...)` に渡す。
- `__exit__` で `del self._llm; gc.collect()` (CUDA レイヤがあれば `empty_cache`)。

### 3.7 `segmentation/grounding_dino.py`

- HF `transformers` の `AutoProcessor` + `AutoModelForZeroShotObjectDetection` で `IDEA-Research/grounding-dino-tiny` を使用 (公式 repo インストール不要)。
- `detect(frame_rgb, text, box_thr, text_thr) -> Bbox | None`: top-1 box を返す。閾値未満なら `None`。
- text は GroundingDINO 規約で末尾にピリオド (`"white paper cup."`)。

### 3.8 `segmentation/sam2_tracker.py`

- `sam2.build_sam2_video_predictor(config_yaml, ckpt_path)` を `__enter__` でロード。
- `track(frames, init_bbox)`:
  - `predictor.init_state(...)` をフレーム列で初期化 (一時ディレクトリにフレームを png 書き出しして渡す方式が公式安定)。
  - `predictor.add_new_points_or_box(... box=init_bbox, frame_idx=0)`。
  - `predictor.propagate_in_video()` で全フレームのマスクを取得。
- 戻り値: `np.ndarray` shape `(T, H, W)` dtype bool。
- 失敗 (空マスク率 > config) は呼び出し側で判定。

### 3.9 `inpainting/sd2_inpaint.py`

クラス名は `SDInpainter` (SD1.5/SD2 共通) とし、`InpaintConfig.model_id` で SD1.5/SD2 のいずれにも切替可能。

- `diffusers.StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=torch.float16)` を `__enter__` でロード。
- 低 VRAM オプション (config で全制御):
  - `enable_attention_slicing()`
  - `enable_vae_slicing()`
  - `enable_vae_tiling()` (任意)
  - `enable_model_cpu_offload()` ← `low` プロファイルで既定 ON。これにより `to(device)` は呼ばない (パイプラインが自動で各層を GPU↔CPU 移動)。
  - `enable_xformers_memory_efficient_attention()` は try。
- `inpaint(frame_rgb, mask, prompt, negative_prompt, seed, num_inference_steps, guidance_scale, resolution) -> np.ndarray`:
  - PIL に変換、`resolution`×`resolution` にリサイズ (config 値、`low` は 512)。
  - 推論 → 元解像度に戻す → numpy uint8 RGB を返す。
  - `generator = torch.Generator(device).manual_seed(seed)`。
- マスクは config の `erode_px` で内側に侵食 (scipy `binary_erosion`)。
- OOM 時の自動降格: `try / except torch.cuda.OutOfMemoryError` で (1) attention slicing 強制 ON → (2) `enable_model_cpu_offload()` 強制 → (3) それでも失敗ならフレーム単位で skip し WARN。

### 3.10 Pipeline ステージ

- `stage_prompts.run(cfg) -> Path`: prompts.json を返す。既存なら skip (`--force` で上書き)。
- `stage_masks.run(cfg, episodes) -> None`: ep × camera で実行、`work/masks/...` に png 列を吐く。失敗は `skipped.jsonl` に追記。
- `stage_inpaint.run(cfg, prompts, episodes) -> None`: ep × prompt × camera で実行、`work/inpainted_videos/...` に mp4。
- `stage_assemble.run(cfg, prompts, episodes) -> None`: 元データコピー + 拡張 append + finalize。
- `orchestrator.Orchestrator.run_all()`: 上 4 つを順に呼ぶ。state.json で完了単位を skip。

### 3.11 CLI (`cli.py`)

`argparse` で 5 サブコマンド (`prompts` / `masks` / `inpaint` / `assemble` / `run`)。共通オプション `--config`, `--force`, `--log-level`。エントリは `__main__.py` から `cli.main()`。

---

## 4. データ構造の変更

該当なし (新規作成のみ)。LeRobot v2 規約に従う点は `docs/glossary.md` `docs/development-guidelines.md` に既述。

---

## 5. 影響範囲の分析

新規プロジェクトのため既存影響なし。**ただしクロスプラットフォーム配慮として以下を必須**とする。

| 項目 | 対応 |
|---|---|
| 改行コード | `.gitattributes` で `* text=auto eol=lf` を強制。`.md` `.py` `.yaml` は LF。 |
| エンコーディング | 全テキスト UTF-8 (BOM 無し)。Python 側は `open(..., encoding="utf-8")` 明示。 |
| パス区切り | `pathlib.Path` 徹底。文字列結合・`os.path.join` 禁止。 |
| 動画コーデック | `libx264` を既定 (Win/Linux 同等)。`imageio-ffmpeg` 同梱バイナリで OS 中立。 |
| デバイス | `device = "cuda" if torch.cuda.is_available() else "cpu"` で分岐 (CPU はテスト用)。 |
| モデルパス | デフォルトは **リポジトリ相対**。任意配置は config で対応。 |
| データパス | config 必須。デフォルト無し (誤実行防止)。`configs/default.yaml` には `${LEROBOT_DATA_ROOT}/...` のような環境変数展開例を記載。 |

---

## 6. 検証戦略

| レベル | 内容 | 必要 GPU | コマンド |
|---|---|---|---|
| 静的 | ruff check / format / mypy | 不要 | `ruff check . && ruff format --check . && mypy src/` |
| 個人パス検査 | repo 内に個人絶対パス (`C:\Users\<name>\` `/home/<name>/` 等) が無いこと | 不要 | `rg -n -i "C:\\\\Users\\\\|/home/[a-z]+/" -g '!work/' -g '!models/' -g '!.git/'` |
| 単体 (Fake) | config / parquet io / lerobot v2 io / 全ステージ Fake 注入 | **不要** | `pytest -m "not slow"` |
| 往復 | 合成データを Writer で書いて Reader で読み戻し一致 | 不要 | `tests/test_lerobot_v2_io.py` |
| スモーク E2E (Fake) | 1 ep × 1 prompt × 5 frame でパイプライン通し (Fake モデル) | **不要** | `tests/test_smoke_pipeline.py` |
| 実モデル (slow, low プロファイル) | 各モデルの最小変種を 256×256 / 1 frame / steps=10 で起動確認 | **6GB VRAM** | `pytest -m slow` |
| 実データ小規模 | `vram_profile=low, range.max_episodes=1, num_prompts=1` で `run` | 6GB VRAM | `python -m lerobot_augment run --config configs/default.yaml` |
| 出力検査 | `inspect_dataset.py` で出力データセットの整合性確認 | 不要 | `python scripts/inspect_dataset.py --root <output>` |
| 移植性 | clone 済み別マシンで pytest (slow 除外) が PASS | 不要 | README に手順記載 |

---

## 7. リスクと対応

| リスク | 影響 | 対応 |
|---|---|---|
| SAM2 のインストールが OS 依存 (CUDA build / setup.py) | Windows でビルド失敗 | README に「Linux 推奨、Windows は WSL2 または事前ビルド済 wheel」と注記。コア機能は Protocol 注入で SAM2 無くても他テスト動作可 |
| llama-cpp-python の CUDA wheel 不一致 | 起動時失敗 | README に CUDA 12.x 対応 wheel の URL 例を記載 |
| GroundingDINO で対象未検出 | エピソード skip 多発 | `box_thr` を config で下げて再実行可能にする |
| SD2 の OOM | 拡張失敗 | attention slicing 強制 ON + 解像度を 512 にリサイズして処理 |
| 動画コーデック差異 | 再エンコード後の劣化 | crf=18 既定、`imageio-ffmpeg` 同梱バイナリで OS 中立 |
| 出力データセット容量肥大 | ディスク逼迫 | `range.max_episodes` で部分実行、中間 PNG マスクは Stage3 完了後に削除する設定オプション |

---

## 8. オープン項目 (実装中に決める)

- `inspect_dataset.py` の出力フォーマット (JSON/表形式)。
- `state.json` のロック戦略 (単一プロセス前提なので fcntl/msvcrt 排他は当面不要)。
- 中間マスク削除オプションの実装可否 (MVP では保持)。
- xformers の有効化条件 (環境次第)。
