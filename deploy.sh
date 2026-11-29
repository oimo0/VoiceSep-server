#!/usr/bin/env bash
# VoiceSep-server デプロイスクリプト (冪等。再実行 = 更新 + 再起動)
#
# やること:
#   1. 依存チェック (python3 / ffmpeg / ffprobe)
#   2. .venv を作り requirements.txt を入れる
#   3. 分離モデル (Kim Vocal 2 fp32) が無ければ Hugging Face から取得し検証
#   4. .env が無ければ .env.example から生成
#   5. systemd ユーザーサービスとして起動 (使えない環境では nohup に切替)
#   6. /health で疎通確認
#
# 使い方: リポジトリを clone した先で ./deploy.sh
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

MODEL_PATH="$ROOT/models/Kim_Vocal_2.onnx"
MODEL_URL="https://huggingface.co/uddompang/kamvox-voice-separator/resolve/main/kim-vocal-2.onnx"
MODEL_SIZE=66759214
# 検証済み md5 は 2 つ: HF 配布ファイルと、アプリ側 ai-test で検証したコピー。
# ONNX のシリアライズ差で md5 は異なるが、推論出力がビット単位で一致することを
# 実測で確認済み (TESTING.md 参照)。
MODEL_MD5S="cd408029b4ce8a5736d8230ebcc71748 fa29b9d118ba4ad14a000254a60114b8"

echo "== VoiceSep-server deploy =="
echo "root: $ROOT"

# git clone 経由で置かれている場合は最新化する (失敗しても続行)
if [ -d .git ]; then
  git pull --ff-only || echo "WARN: git pull に失敗しました (現在の内容で続行)"
fi

# --- 1. 依存チェック ---
command -v python3 >/dev/null || { echo "ERROR: python3 が必要です"; exit 1; }
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
  echo "ERROR: ffmpeg / ffprobe が見つかりません。先に入れてください:"
  echo "  sudo apt-get update && sudo apt-get install -y ffmpeg"
  exit 1
fi
echo "python3: $(python3 --version 2>&1), ffmpeg: OK"

# --- 2. venv + 依存 ---
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
echo "venv: OK (.venv)"

# --- 3. モデル ---
need_model=1
if [ -f "$MODEL_PATH" ]; then
  sz=$(stat -c%s "$MODEL_PATH")
  if [ "$sz" = "$MODEL_SIZE" ]; then need_model=0; fi
fi
if [ "$need_model" = "1" ]; then
  echo "モデルをダウンロードします: $MODEL_URL"
  mkdir -p models
  curl -fL --retry 3 -o "$MODEL_PATH.tmp" "$MODEL_URL"
  mv "$MODEL_PATH.tmp" "$MODEL_PATH"
fi
sz=$(stat -c%s "$MODEL_PATH")
md5=$(md5sum "$MODEL_PATH" | awk '{print $1}')
echo "model: $MODEL_PATH ($sz bytes, md5=$md5)"
md5_ok=0
for known in $MODEL_MD5S; do [ "$md5" = "$known" ] && md5_ok=1; done
if [ "$sz" != "$MODEL_SIZE" ] || [ "$md5_ok" != "1" ]; then
  echo "ERROR: モデルの検証に失敗しました (想定: $MODEL_SIZE bytes / md5 は検証済みのいずれか)"
  echo "手動で Kim Vocal 2 (fp32) の ONNX を $MODEL_PATH に置いてから再実行してください。"
  echo "検証済みのコピーが Android アプリ側の ai-test/models/Kim_Vocal_2.onnx にもあります。"
  exit 1
fi

# --- 4. .env ---
if [ ! -f .env ]; then
  cp .env.example .env
  echo ".env を .env.example から生成しました (VOICESEP_API_TOKEN 等を必要に応じて編集)"
fi
PORT=$(grep -E '^VOICESEP_PORT=' .env | tail -1 | cut -d= -f2 | tr -d '[:space:]')
PORT=${PORT:-8787}

# --- 5. 起動 ---
mkdir -p data/logs
if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  UNIT_DIR="$HOME/.config/systemd/user"
  mkdir -p "$UNIT_DIR"
  sed -e "s|__DIR__|$ROOT|g" voicesep-server.service.in > "$UNIT_DIR/voicesep-server.service"
  systemctl --user daemon-reload
  systemctl --user enable voicesep-server.service >/dev/null 2>&1 || true
  systemctl --user restart voicesep-server.service
  echo "systemd ユーザーサービスで起動しました: systemctl --user status voicesep-server"
  echo "注意: ログアウト後も動かし続けるには loginctl enable-linger $USER が必要です (未設定の場合)"
else
  echo "systemd ユーザーセッションが使えないため nohup で起動します"
  if [ -f voicesep-server.pid ] && kill -0 "$(cat voicesep-server.pid)" 2>/dev/null; then
    kill "$(cat voicesep-server.pid)" || true
    sleep 2
  fi
  nohup .venv/bin/python server.py >> data/logs/nohup.log 2>&1 &
  echo $! > voicesep-server.pid
  echo "nohup 起動: pid $(cat voicesep-server.pid) (停止: kill \$(cat voicesep-server.pid))"
fi

# --- 6. 疎通確認 ---
ok=0
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/tmp/voicesep-health.json 2>/dev/null; then
    ok=1; break
  fi
  sleep 1
done
if [ "$ok" = "1" ]; then
  echo "health: $(cat /tmp/voicesep-health.json)"
  echo "== デプロイ完了: http://<このサーバーのアドレス>:$PORT =="
  echo "アプリの設定で サーバーURL に上記を入れ、トークンを設定した場合は同じ値を入れてください。"
else
  echo "ERROR: /health に接続できませんでした。ログを確認してください:"
  echo "  tail -50 data/logs/server.log"
  exit 1
fi
