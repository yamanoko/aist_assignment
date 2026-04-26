# ユビキタス言語定義 (Glossary)

本書は本プロジェクトで使用するドメイン用語・ビジネス用語・UI 用語を、英日・コード上の命名と対応付けて定義する。すべての PR・ドキュメント・コードは本書の語彙を優先して使用する。

---

## 1. ロボット学習・データセット領域

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| データセット | dataset | `dataset`, `LeRobotV2Reader/Writer` | LeRobot v2 形式の 1 root ディレクトリ全体 |
| エピソード | episode | `episode`, `episode_index` | 1 つの連続したロボット動作軌跡。複数フレームを含む |
| フレーム | frame | `frame`, `frame_index` | 動画 1 コマ + 同期した観測・アクション 1 ステップ |
| タスク | task | `task`, `task_index` | エピソードに紐づく自然言語の指示 (例: "pick up the white paper cup") |
| カメラ | camera | `camera`, `cam` | 映像センサのチャンネル名 (例: `cam_high`) |
| 観測 | observation | `observation.state`, `observation.images.<cam>` | センサ入力。状態ベクトルと画像を含む |
| アクション | action | `action` | ロボットへの制御出力 (関節目標等) |
| チャンク | chunk | `chunk_id` | LeRobot v2 が parquet/video を束ねる単位 (`chunk-000` 等) |
| メタ | meta | `meta/*.json(l)` | データセットの自己記述ファイル群 (`info.json`, `episodes.jsonl`, `tasks.jsonl`) |
| FPS | fps | `fps` | 動画フレームレート (`info.json` で定義) |
| 拡張 | augmentation | `augment`, `augmented_episode` | 元エピソードからテクスチャ等を変更して派生させたエピソード |
| 拡張倍率 | augmentation factor | `num_prompts` | 1 元エピソードあたりの拡張エピソード数 |

---

## 2. パイプライン・処理段階

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| ステージ | stage | `stage_*` | パイプラインの 1 段階 (Prompts/Masks/Inpaint/Assemble) |
| オーケストレータ | orchestrator | `Orchestrator` | 全ステージを順序実行する制御クラス |
| 中間成果物 | artifact | `work_dir`, `prompts.json`, `masks/`, `inpainted_videos/` | ステージ間でやり取りされるキャッシュ |
| 再開可能 | resumable | `state.json` | 既完了単位を skip して途中再開する仕組み |
| スキップ | skip | `skipped.jsonl` | 失敗エピソードを安全に除外して継続する仕組み |
| 状態ファイル | state file | `state.json` | ステージ毎の完了状態を保持 |
| 構成ファイル | config | `AppConfig`, `configs/default.yaml` | 実行時設定 (pydantic) |

---

## 3. プロンプト生成 (Stage 1)

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| プロンプト | prompt | `prompt`, `Prompt` | 拡散モデル入力のテキスト指示 |
| ポジティブプロンプト | positive prompt | `positive` | 生成したい内容を指示 |
| ネガティブプロンプト | negative prompt | `negative` | 生成を避けたい内容を指示 |
| 対象オブジェクト | target object | `target_object_text` | 拡張対象 (例: "white paper cup") |
| プロンプト ID | prompt id | `prompt_id` | プロンプトの一意識別子 |
| ラベル | label | `label` | プロンプトの短い識別名 (例: `kraft_brown_paper_cup`) |
| LLM | LLM | `PromptGenerator` | プロンプト自動生成に使う言語モデル (Qwen2.5-7B) |
| 量子化 | quantization | `gguf`, `Q4_K_M` | モデル重みの低ビット圧縮 |

---

## 4. セグメンテーション (Stage 2)

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| マスク | mask | `mask`, `MaskArray` | 対象オブジェクトのピクセル領域 (binary) |
| バウンディングボックス | bounding box | `bbox`, `Bbox` | (x1, y1, x2, y2) のオブジェクト領域 |
| 接地 | grounding | - | テキストを画像上の位置に対応付けること |
| テキスト接地検出 | text-grounded detection | `GroundingDINOWrapper.detect` | テキスト→bbox の検出 |
| トラッキング | tracking | `SAM2VideoTracker.track` | フレーム間でマスクを伝搬させること |
| 追跡器 | tracker | `SAM2VideoTracker` | SAM2 video predictor のラッパ |
| 信頼度しきい値 | confidence threshold | `box_thr`, `text_thr` | GroundingDINO の検出閾値 |
| マスク侵食 | mask erosion | `erode_px` | マスク縁を内側に縮める処理（編集漏れ防止） |

---

## 5. Inpainting (Stage 3)

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| インペインティング | inpainting | `inpaint`, `SD2Inpainter` | マスク領域を条件付き再生成する手法 |
| 拡散モデル | diffusion model | `SD2`, `pipeline` | 確率的ノイズ除去で画像生成するモデル |
| 推論ステップ数 | inference steps | `num_inference_steps` | 拡散モデルの逆過程ステップ数 |
| ガイダンススケール | guidance scale | `guidance_scale` | テキスト条件への忠実度 |
| シード | seed | `seed`, `episode_seed` | 乱数シード (再現性のため固定) |
| 注意分割 | attention slicing | `enable_attention_slicing` | VRAM 節約のための注意計算分割 |

---

## 6. データセット組み立て (Stage 4)

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| 親エピソード | source episode | `source_episode_index` | 拡張元のエピソード |
| 拡張エピソード | augmented episode | `new_episode_index` | 生成された派生エピソード |
| 拡張タスク | augmented task | `augmented_task` | 拡張エピソードに付与する task 文 (元タスク + プロンプト説明) |
| 完全コピー | deep copy | `copy_from` | 元データをそのまま出力先にコピーする操作 |
| 整合化 | finalize | `finalize` | `info.json` の総数を最終確定する操作 |

---

## 7. CLI / 操作

| 日本語 | 英語 | コード上の命名 | 定義 |
|---|---|---|---|
| サブコマンド | subcommand | `prompts`, `masks`, `inpaint`, `assemble`, `run` | CLI の処理単位 |
| 設定ファイル | config file | `--config configs/default.yaml` | 実行時設定の YAML |
| 強制再実行 | force | `--force` | キャッシュを無視して再計算 |
| 検査 | inspect | `scripts/inspect_dataset.py` | データセット構造の確認スクリプト |

---

## 8. 用語の使用ルール

1. **日本語ドキュメントでは「日本語」列を、英語識別子では「コード上の命名」列を必ず使用**する。
2. 同義語の混用を避ける（例: 「タスク」と「指示」を混ぜない、「マスク」と「セグメント」を混ぜない）。
3. 新規用語を追加する時は本書を更新してから使用する。
4. LeRobot v2 標準用語 (`episode`, `task`, `chunk`, `observation.state` 等) は **改名しない**。LeRobot エコシステムとの相互運用を最優先する。
5. ロボット学習領域での慣用 (例: `policy`, `rollout`, `trajectory`) を本ツールで使う時は本書に追加してから用いる。
