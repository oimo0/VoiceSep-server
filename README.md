# VoiceSep-server

Android アプリ **VoiceSep**（jp.asro.voicesep）の「サーバーで処理」用バックエンド。
動画・音声ファイルを受け取り、AI（Kim Vocal 2 / MDX-Net、ONNX Runtime CPU）で声と伴奏を分離して返す。
API はアプリ側 SPEC.md の設計に準拠し、キュー可視化のための互換拡張
（追加フィールド + `GET /v1/queue`）を含む。アプリ v0.3.2 以降は待機件数を
「サーバー待機中：前にN件」と表示できる。

v1.1.0〜: 音声ファイル（mp3 等）も入力できる。音声のみ入力で `format=mp4`
の場合は、元映像の代わりに ffmpeg の showwaves で生成した波形アニメーション
動画（1280x720 / 30fps）を映像トラックにして返す（アプリ v0.3.4〜対応）。

## クイックスタート（デプロイ）

前提: Linux、python3 (3.10+)、ffmpeg / ffprobe、curl、インターネット
（初回のみ: pip とモデル取得）。

```bash
git clone https://github.com/oimo0/VoiceSep-server.git
cd VoiceSep-server
./deploy.sh
```

`deploy.sh` は冪等で、venv 作成 → 依存インストール → モデル取得・検証 →
`.env` 生成 → systemd ユーザーサービス起動（使えない環境では nohup）→
`/health` 疎通確認までを一括で行う。再実行すると最新化して再起動する。

起動後、アプリの「設定」でサーバーURL（例: `http://<サーバー>:8787`）を入れる。
`.env` の `VOICESEP_API_TOKEN` を設定した場合は、アプリ側にも同じトークンを入れること。

systemd を使わない手動起動:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# models/Kim_Vocal_2.onnx を配置 (deploy.sh は自動取得する)
.venv/bin/python server.py
```

## 構成

| ファイル | 役割 |
|---|---|
| `server.py` | HTTP API・FIFO キュー・単一ワーカー・スイーパー（標準ライブラリのみ） |
| `separation.py` | 分離コア。アプリの ai-test で検証済みの UVR 互換 STFT/ISTFT + MDX 推論を移植（参照実装と出力ビット一致を実測） |
| `deploy.sh` | ワンコマンドデプロイ |
| `voicesep-server.service.in` | systemd ユーザーサービス雛形（deploy.sh がパスを埋めて配置） |
| `scripts/smoke_test.py` | 投稿→ポーリング→DL の確認用クライアント |
| `TESTING.md` | ローカル検証の実測記録 |

処理の流れ（1 ジョブ）:

1. アップロードをジョブ専用ディレクトリに保存し、検証（形式・長さ・サイズ）
2. ffmpeg で音声を 44.1kHz ステレオ WAV に抽出
3. Kim Vocal 2 (fp32) でボーカルステムを推定（チャンク単位で進捗更新・キャンセル可）
4. 出力整形: `vocals` = ボーカルステム / `no_vocals` = mix − 1.009 × ボーカル
5. フォーマット変換: wav はそのまま / mp3 は libmp3lame 192kbps /
   mp4 は元動画の映像（コピー）+ AAC 音声で再多重化。入力が音声のみの
   場合は、ffmpeg の showwaves（mode=cline / scale=sqrt、1280x720 / 30fps）
   で生成した波形アニメーション動画を映像にする（カバーアート等の
   attached_pic は映像とみなさない）

推論は **CPU のみ**。ONNX Runtime の intraOp スレッドに全コアを使い、
ワーカーは 1 件ずつ FIFO で処理する（GPU は使わない: 対象機の GTX 660 Ti は
Kepler 世代で現行 PyTorch / ONNX Runtime CUDA が対応外のため）。

## API

認証: `Authorization: Bearer <VOICESEP_API_TOKEN>`（トークン未設定時は認証なし。
ネットワークに公開する場合は必ず設定すること）。エラーは全て
`{"error": {"code": ..., "message": ...}}` 形式で、日本語メッセージ付き。

### POST /v1/separate/jobs
multipart/form-data: `file`（動画または音声ファイル、必須）, `type` = `music|speech`（必須）,
`output` = `vocals|no_vocals`（必須）, `format` = `mp4|wav|mp3`（省略時 mp4）。
音声のみ入力 + `format=mp4` では波形アニメーション動画が返る（v1.1.0〜）。
→ `202 {"job_id": "sep_...", "status": "queued", "progress": 0, "jobs_ahead": 0, "queue_position": 1}`

### GET /v1/separate/jobs/{id}
`{"job_id", "status", "progress"}` に加え、待機中は `jobs_ahead`
（自分の前に処理される件数）と `queue_position`（jobs_ahead + 1）、
処理中は両方 0、成功時は `result_size_bytes` / `downloaded`、失敗時は
`error` を返す（いずれも互換な追加フィールド）。
`status` は `queued | running | succeeded | failed | cancelled`。

### GET /v1/separate/jobs/{id}/result
成功時のみファイル本体を返す（未完了は 409）。**ダウンロードが完了すると
結果ファイルは即削除される**（2 回目は 409 `result_unavailable`）。

### DELETE /v1/separate/jobs/{id}
待機中なら即キャンセル、処理中ならチャンク境界で中断する。

### GET /v1/queue
```json
{"processing": "sep_... or null", "processing_count": 0,
 "queued": 2, "queued_job_ids": ["sep_...", "sep_..."]}
```

### GET /health
`{"ok": true, "version": ..., "model_loaded": true, "queue": {...}}`（認証不要）

主なエラーコード: `unauthorized`(401), `invalid_parameter`(400),
`job_not_found`(404), `job_not_finished`(409), `result_unavailable`(409),
`file_too_large`(413), `queue_full`(429), `internal_error`(500)。

## クリーンアップ方針（不要ファイルはすぐに消す）

- **入力ファイル**: 分離に不要になった時点で即削除する。音声フォーマット
  （wav/mp3）は音声抽出の直後、mp4 は再多重化の直後。失敗・キャンセル時は
  ジョブの全ファイルを即削除する。
- **中間ファイル**（抽出 WAV、分離 WAV）: 工程が終わるたびに削除し、
  成功時にジョブディレクトリへ残るのは結果ファイルだけ。
- **結果ファイル**: ダウンロード成功の直後に削除。ダウンロードされなかった
  結果は **30 分（`VOICESEP_RESULT_TTL_MIN`）で自動削除**され、ジョブ記録も
  破棄される（以後は 404）。
- **孤児ファイル**: サーバー再起動で記録が消えたジョブディレクトリは起動時に
  全削除。それ以外も 1 時間以上残った未知のディレクトリは定期スイープで削除。
- **残すのはログだけ**: `data/logs/server.log`（5MB × 3 世代のローテーション）。
  ジョブ記録はメモリ上のみで、終了後 1 時間で破棄される。

## 設定（環境変数 / .env）

`.env.example` を参照。主なもの:

| 変数 | 既定値 | 内容 |
|---|---|---|
| `VOICESEP_HOST` / `VOICESEP_PORT` | `0.0.0.0` / `8787` | 待受 |
| `VOICESEP_DATA_DIR` | `./data` | ジョブ一時領域とログ（メインサーバーでは `/mnt/storage/...` 推奨） |
| `VOICESEP_MODEL_PATH` | `./models/Kim_Vocal_2.onnx` | 分離モデル |
| `VOICESEP_API_TOKEN` | （空=認証なし） | Bearer トークン |
| `VOICESEP_RESULT_TTL_MIN` | `30` | 未 DL 結果の保持分 |
| `VOICESEP_MAX_UPLOAD_MB` | `2048` | アップロード上限 |
| `VOICESEP_MAX_DURATION_SEC` | `1200`（20 分） | 動画の長さ上限 |
| `VOICESEP_MAX_QUEUE` | `20` | 受付上限（超過は 429） |
| `VOICESEP_INTRA_OP_THREADS` | `0`（全コア） | ORT intraOp スレッド |

## 動作環境の目安

- RAM: サーバープロセスの実測 RSS は約 1.1GB（検証環境）。余裕を見て 4GB 以上推奨。
- ディスク: モデル 64MB + 環境 約 1GB + ジョブ一時領域（結果は即削除されるため小さい）。
- 処理時間は CPU 性能依存。検証 VM（共有 1.5 コア相当）では 18 秒の動画が
  約 36 秒。本番機（メインサーバー）の実測は未実施。
