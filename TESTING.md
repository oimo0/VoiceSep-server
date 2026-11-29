# TESTING — ローカル検証記録 (2026-11-29)

検証環境: 開発 VM (Linux, 4 vCPU 表示 / 共有 1.5 コア相当, RAM 6GB セル制限)。
Python 3.12.3, numpy 2.5.5, onnxruntime 1.32.0 (リポジトリの .venv)。
テスト素材はアプリ側 ai-test の合成ミックス (18 秒: 声のみ 6s + 音楽のみ 6s +
混合 6s) と、それを映像付き MP4 化したもの (testsrc2 + AAC)。

本番サーバー (メインサーバー) での実測は未実施。デプロイ手順は README 参照。

## 1. 分離コアの等価性 (separation.py vs 検証済み参照実装)

参照実装 = アプリ ai-test/test_separation.py (検証済み)。同一ミックス・同一
モデルで demix を別プロセス実行し、ボーカルステムを比較:

- サーバー実装 vs 参照実装 (同一モデル): **max|diff| = 0.000e+00, corr = 1.00000000**
  （ビット単位で一致）
- Hugging Face 配布モデル (`uddompang/kamvox-voice-separator` の
  `kim-vocal-2.onnx`, 66,759,214 bytes, md5 cd408029b4ce8a5736d8230ebcc71748) は
  ai-test の検証済みコピー (md5 fa29b9d118ba4ad14a000254a60114b8) とファイルの
  md5 が異なるが、**推論出力はビット単位で一致** (max|diff| = 0)。
  deploy.sh は両方の md5 を検証済みとして受理する。
- 1 チャンク約 5.7 秒音声。18 秒素材 = 4 チャンクで約 33〜37 秒/回 (この VM)。
  単体プロセスのピーク RSS は 1.2〜2.7GB (ORT アリーナ依存)、
  サーバー常駐時の実測 RSS は約 1.1GB。

## 2. API 実地テスト (全項目パス、失敗ゼロ)

`server.py` を起動し、実 HTTP で検証した (ドライバは一時スクリプト。
同等の確認は scripts/smoke_test.py でも可能)。

### キュー可視化
3 件を連続投稿した直後の応答と状態:

| ジョブ | 投稿直後 jobs_ahead | queue_position |
|---|---|---|
| job1 (mp4 / no_vocals) | 0 | 1 |
| job2 (wav / vocals) | 1 | 2 |
| job3 (mp3 / no_vocals) | 2 | 3 |

`GET /v1/queue` → `{"processing": "<job1>", "processing_count": 1, "queued": 2,
"queued_job_ids": ["<job2>", "<job3>"]}`。
待機中 job3 の状態取得でも `jobs_ahead: 2, queue_position: 3` を確認。

### 正常系と削除
- job1 (18 秒 MP4): **36 秒で succeeded**。成功直後のジョブディレクトリは
  `result.mp4` のみ（入力・中間ファイルは削除済み）。
  結果は 835,059 bytes、映像 h264 + 音声 AAC。
- 結果ダウンロード直後にジョブディレクトリごと消滅。2 回目の DL は
  `409 result_unavailable`。
- job2 (wav) 3,175,244 bytes / job3 (mp3) 433,885 bytes も同様に成功し、
  DL 後にディレクトリ消滅。終了後に `/v1/queue` は空。

### 結果の音質 (分離が効いているか)
- job2 の vocals WAV: 声のみ区間 **+40.9 dB** / 音楽のみ区間 **−48.8 dB** /
  混合区間の真の声との相関 **0.996** — 参照実装の検証値と完全一致。
- job1 (mp4, no_vocals) の音声: 声のみ区間 RMS 0.0016 (元 0.1614 = 声が消えた)、
  音楽のみ区間 RMS 0.1639 (元 0.1641 = 音楽は保持)。
- job3 (mp3, no_vocals) も同傾向 (声区間 0.0014 / 音楽区間 0.1592)。

### エラー・キャンセル・転送方式
- `output=bad_value` → `400 invalid_parameter`
  （「output は vocals か no_vocals を指定してください」）
- 未知の job_id → `404 job_not_found`
- 未完了ジョブの result 取得 → `409 job_not_finished`
- 処理中ジョブへ DELETE → 状態が `cancelled` になり、ジョブディレクトリも削除
- アプリと同じ **chunked 転送**でのアップロードも 202 → succeeded を確認

### 認証と TTL (別インスタンス: ポート 8788, トークン設定, TTL=0.02 分で短縮)
- トークンなし `GET /v1/queue` → `401 unauthorized`、トークンあり → 200。
  `/health` は認証なしで 200。
- ジョブ成功後、結果を DL せずに TTL + スイープ周期 (30 秒) 経過 →
  結果ファイルとジョブディレクトリが削除され、状態取得は `404` になった。

## 3. 未検証のもの

- 本番サーバー (メインサーバー) へのデプロイと実測 (deploy.sh は用意済み、
  実行はサーバー側の操作が必要)。
- 実写動画・長尺 (上限 20 分) での処理時間と音質。
- アプリ実機 (v0.3.2) からの接続 (API 契約は v0.3.1 の RemoteEngine と互換 +
  追加フィールドのみのため、旧アプリでも動作する)。
