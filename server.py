#!/usr/bin/env python3
"""VoiceSep-server: VoiceSep アプリ (jp.asro.voicesep) 用の音声分離サーバー。

API はアプリの SPEC.md に準拠 (非同期ジョブ方式)。キュー可視化のため
互換な追加フィールド (jobs_ahead / queue_position) と GET /v1/queue を足してある。

  POST   /v1/separate/jobs            multipart(file, type, output, format) -> 202
  GET    /v1/separate/jobs/{id}       状態 + キュー位置
  GET    /v1/separate/jobs/{id}/result 結果ファイル (成功時のみ、DL 後は削除)
  DELETE /v1/separate/jobs/{id}       キャンセル
  GET    /v1/queue                    {processing, queued, ...}
  GET    /health                      死活 + モデル読込状態

設計方針:
  - CPU 推論のみ (ONNX Runtime CPU, Kim Vocal 2 fp32)。単一ワーカーが
    FIFO キューを 1 件ずつ処理する。ORT の intraOp スレッドは全コア使用。
  - 標準ライブラリ + numpy + onnxruntime だけで動く (Web フレームワークなし)。
    動画の音声抽出 / MP3 化 / MP4 再多重化は ffmpeg CLI を使う。
  - 音声ファイル (mp3 等) も入力できる。音声のみ入力で format=mp4 の場合は、
    元映像の代わりに ffmpeg の showwaves で生成した波形アニメーション動画
    (1280x720 / 30fps) を映像トラックにする (v1.1.0〜)。
  - 不要ファイルは即削除する (README の「クリーンアップ方針」参照)。

設定は環境変数または同ディレクトリの .env で行う (.env.example 参照)。
"""
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from urllib.parse import urlparse

import separation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_VERSION = "1.1.0"


# ---------- 設定 ----------

def _load_dotenv():
    path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


HOST = _env("VOICESEP_HOST", "0.0.0.0")
PORT = int(_env("VOICESEP_PORT", "8787"))
DATA_DIR = _env("VOICESEP_DATA_DIR", os.path.join(BASE_DIR, "data"))
MODEL_PATH = _env("VOICESEP_MODEL_PATH",
                  os.path.join(BASE_DIR, "models", "Kim_Vocal_2.onnx"))
API_TOKEN = _env("VOICESEP_API_TOKEN", "")
RESULT_TTL_SEC = float(_env("VOICESEP_RESULT_TTL_MIN", "30")) * 60.0
MAX_UPLOAD_BYTES = int(float(_env("VOICESEP_MAX_UPLOAD_MB", "2048")) * 1024 * 1024)
MAX_DURATION_SEC = float(_env("VOICESEP_MAX_DURATION_SEC", "1200"))
MAX_QUEUE = int(_env("VOICESEP_MAX_QUEUE", "20"))
INTRA_OP_THREADS = int(_env("VOICESEP_INTRA_OP_THREADS", "0"))  # 0 = 全コア
RECORD_RETENTION_SEC = 3600.0     # 終了ジョブの記録 (メモリ上) を保持する時間
ORPHAN_MIN_AGE_SEC = 3600.0       # 孤児ジョブ dir とみなす最小経過時間
FFMPEG_TIMEOUT_SEC = 900

JOBS_DIR = os.path.join(DATA_DIR, "jobs")
LOG_DIR = os.path.join(DATA_DIR, "logs")

FORMAT_CONTENT_TYPES = {"mp4": "video/mp4", "wav": "audio/wav", "mp3": "audio/mpeg"}
VALID_TYPES = ("music", "speech")
VALID_OUTPUTS = ("vocals", "no_vocals")
VALID_FORMATS = ("mp4", "wav", "mp3")


# ---------- ログ ----------

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(JOBS_DIR, exist_ok=True)

logger = logging.getLogger("voicesep")
logger.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
_fh = RotatingFileHandler(os.path.join(LOG_DIR, "server.log"),
                          maxBytes=5 * 1024 * 1024, backupCount=3,
                          encoding="utf-8")
_fh.setFormatter(_fmt)
logger.addHandler(_fh)
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_sh)


# ---------- エラー ----------

class ApiError(Exception):
    def __init__(self, http_status, code, message):
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message


class JobError(Exception):
    """ジョブ失敗 (コード + 利用者向け日本語メッセージ)。"""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class JobCancelled(Exception):
    pass


# ---------- ジョブ管理 ----------

class JobStore:
    """ジョブ記録 (メモリ) と FIFO キュー。ファイル実体は JOBS_DIR 配下。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jobs = {}            # job_id -> dict
        self.queue = deque()      # queued な job_id (FIFO)
        self.processing_id = None

    def jobs_ahead(self, job):
        """そのジョブより先に処理される件数 (処理中 1 件 + 前の待機件数)。"""
        if job["status"] == "running":
            return 0
        if job["status"] != "queued":
            return 0
        try:
            idx = list(self.queue).index(job["id"])
        except ValueError:
            return 0
        return idx + (1 if self.processing_id else 0)

    def payload(self, job):
        p = {
            "job_id": job["id"],
            "status": job["status"],
            "progress": job["progress"],
        }
        if job["status"] == "queued":
            ahead = self.jobs_ahead(job)
            p["jobs_ahead"] = ahead
            p["queue_position"] = ahead + 1
        elif job["status"] == "running":
            p["jobs_ahead"] = 0
            p["queue_position"] = 0
        if job["status"] == "failed" and job.get("error"):
            p["error"] = job["error"]
        if job["status"] == "succeeded":
            p["result_size_bytes"] = job.get("result_size")
            p["downloaded"] = bool(job.get("downloaded"))
        return p

    def queue_payload(self):
        with self.lock:
            return {
                "processing": self.processing_id,
                "processing_count": 1 if self.processing_id else 0,
                "queued": len(self.queue),
                "queued_job_ids": list(self.queue),
            }


STORE = JobStore()


def _job_dir(job_id):
    return os.path.join(JOBS_DIR, job_id)


def _remove_job_files(job):
    d = job.get("dir")
    if d and os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)


# ---------- ffmpeg ----------

def _run_ffmpeg(job, args, what):
    """ffmpeg を実行する。キャンセル要求時はプロセスを止める。"""
    if job.get("cancel_requested"):
        raise JobCancelled()
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error"] + args,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    job["proc"] = proc
    try:
        _, stderr = proc.communicate(timeout=FFMPEG_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise JobError("processing_timeout", f"{what}がタイムアウトしました")
    finally:
        job["proc"] = None
    if job.get("cancel_requested"):
        raise JobCancelled()
    if proc.returncode != 0:
        tail = (stderr or b"").decode("utf-8", "replace").strip().splitlines()
        logger.warning("ffmpeg failed (%s): %s", what, tail[-1] if tail else "?")
        raise JobError("ffmpeg_failed", what + "に失敗しました")


def _probe_has_video(path):
    """実映像ストリームがあるかを返す。

    MP3 のカバーアート等の attached_pic は映像とみなさない (音声のみ入力として
    扱い、波形動画を生成する)。判定できない場合は False (音声のみ扱い)。
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type:stream_disposition=attached_pic",
             "-of", "json", path],
            capture_output=True, timeout=60)
        if out.returncode != 0:
            return False
        for s in json.loads(out.stdout).get("streams", []):
            if s.get("codec_type") != "video":
                continue
            if (s.get("disposition") or {}).get("attached_pic"):
                continue
            return True
        return False
    except Exception:
        return False


def _probe_duration(path):
    """ffprobe で長さ (秒) を返す。ffprobe が無い / 読めない場合は None。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", path],
            capture_output=True, timeout=60)
        if out.returncode != 0:
            return None
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return None


# ---------- ワーカー ----------

SESSION = None
SESSION_ERROR = None


def _load_session():
    global SESSION, SESSION_ERROR
    try:
        threads = INTRA_OP_THREADS if INTRA_OP_THREADS > 0 else (os.cpu_count() or 1)
        SESSION = separation.create_session(MODEL_PATH, INTRA_OP_THREADS)
        logger.info("model loaded: %s (intra_op_threads=%s)",
                    MODEL_PATH, threads)
    except Exception as e:  # モデルが無くてもサーバー自体は起動し、ジョブ側で落とす
        SESSION_ERROR = e
        logger.error("model load failed: %s: %s", type(e).__name__, e)


def _process_job(job):
    """1 件の分離パイプライン。例外は呼び出し側で受ける。"""
    job_dir = job["dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    input_path = job["input_path"]
    fmt = job["format"]

    def set_progress(p):
        job["progress"] = max(0, min(100, int(p)))

    set_progress(2)
    audio_wav = os.path.join(work_dir, "audio.wav")
    _run_ffmpeg(job, ["-i", input_path, "-vn", "-ac", "2", "-ar", "44100",
                      "-c:a", "pcm_s16le", audio_wav],
                "音声の取り出し")
    if not os.path.exists(audio_wav) or os.path.getsize(audio_wav) <= 44:
        raise JobError("no_audio_track",
                       "音声を取り出せませんでした（音声トラックがない可能性があります）")
    if fmt != "mp4":
        # 音声フォーマットでは入力ファイルはもう不要なので即削除する
        try:
            os.remove(input_path)
        except OSError:
            pass

    if SESSION is None:
        raise JobError("model_unavailable",
                       "分離モデルが読み込めていないため処理できません")
    mix, sr = separation.read_wav_pcm16(audio_wav)
    try:
        os.remove(audio_wav)
    except OSError:
        pass
    if sr != separation.SR:
        raise JobError("invalid_audio", "音声のサンプルレートが想定と異なります")

    set_progress(5)

    def on_chunk(done, total):
        set_progress(5 + (done * 83 // max(1, total)))

    try:
        stem = separation.separate_stem(
            SESSION, mix, job["output"], on_progress=on_chunk,
            is_cancelled=lambda: bool(job.get("cancel_requested")))
    except separation.SeparationCancelled:
        raise JobCancelled()
    del mix
    sep_wav = os.path.join(work_dir, "sep.wav")
    separation.write_wav_pcm16(sep_wav, stem)
    del stem

    set_progress(92)
    result_path = os.path.join(job_dir, "result." + fmt)
    if fmt == "wav":
        os.replace(sep_wav, result_path)
    elif fmt == "mp3":
        _run_ffmpeg(job, ["-i", sep_wav, "-codec:a", "libmp3lame",
                          "-b:a", "192k", result_path], "MP3 への変換")
        os.remove(sep_wav)
    else:  # mp4
        if _probe_has_video(input_path):
            # 元動画の映像と再多重化 (映像はコピー、音声は AAC 化)
            _run_ffmpeg(job, ["-i", input_path, "-i", sep_wav,
                              "-map", "0:v:0", "-map", "1:a:0",
                              "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                              "-shortest", result_path], "動画への書き戻し")
        else:
            # 音声のみ入力: 分離後音声の波形アニメーション動画を生成する。
            # showwaves (cline = 中央基準の波形、sqrt スケールで小さい音も見える)
            # が暗背景に波形を描く。映像と音声は同じ sep_wav 由来なので長さは一致。
            _run_ffmpeg(job, ["-i", sep_wav,
                              "-filter_complex",
                              "[0:a]asplit=2[ain][aw];"
                              "[aw]showwaves=s=1280x720:mode=cline:rate=30:"
                              "scale=sqrt:colors=0x4FC3F7,format=yuv420p[v]",
                              "-map", "[v]", "-map", "[ain]",
                              "-c:v", "libx264", "-preset", "veryfast",
                              "-c:a", "aac", "-b:a", "192k",
                              result_path], "波形動画の生成")
        os.remove(sep_wav)
        try:
            os.remove(input_path)  # 多重化/生成が済んだので入力は即削除
        except OSError:
            pass
    shutil.rmtree(work_dir, ignore_errors=True)

    if job.get("cancel_requested"):
        raise JobCancelled()
    job["result_path"] = result_path
    job["result_size"] = os.path.getsize(result_path)
    set_progress(100)


def _worker_loop():
    while True:
        with STORE.cond:
            while not STORE.queue:
                STORE.cond.wait(timeout=30)
            job_id = STORE.queue.popleft()
            job = STORE.jobs.get(job_id)
            if job is None or job["status"] != "queued":
                continue
            STORE.processing_id = job_id
            job["status"] = "running"
            job["started_at"] = time.time()
            job["progress"] = 1
        logger.info("job start: %s type=%s output=%s format=%s",
                    job_id, job["type"], job["output"], job["format"])
        try:
            _process_job(job)
            with STORE.lock:
                if job.get("cancel_requested"):
                    raise JobCancelled()
                job["status"] = "succeeded"
                job["finished_at"] = time.time()
            logger.info("job succeeded: %s (%d bytes)",
                        job_id, job.get("result_size") or 0)
        except JobCancelled:
            with STORE.lock:
                job["status"] = "cancelled"
                job["finished_at"] = time.time()
            _remove_job_files(job)
            logger.info("job cancelled: %s", job_id)
        except JobError as e:
            with STORE.lock:
                job["status"] = "failed"
                job["error"] = {"code": e.code, "message": e.message}
                job["finished_at"] = time.time()
            _remove_job_files(job)  # 失敗ジョブのファイルは即削除
            logger.info("job failed: %s %s: %s", job_id, e.code, e.message)
        except Exception as e:  # 1 件の失敗でワーカーを止めない
            logger.error("job crashed: %s\n%s", job_id, traceback.format_exc())
            with STORE.lock:
                job["status"] = "failed"
                job["error"] = {"code": "internal_error",
                                "message": "サーバー内部でエラーが発生しました"}
                job["finished_at"] = time.time()
            _remove_job_files(job)
        finally:
            with STORE.lock:
                if STORE.processing_id == job_id:
                    STORE.processing_id = None


# ---------- スイーパー (期限切れ結果・孤児の削除) ----------

def _sweep_once():
    now = time.time()
    evict = []
    with STORE.lock:
        for job in list(STORE.jobs.values()):
            st = job["status"]
            fin = job.get("finished_at")
            if st == "succeeded" and not job.get("downloaded") and fin \
                    and now - fin > RESULT_TTL_SEC:
                _remove_job_files(job)  # 未 DL の結果は TTL で削除
                evict.append(job["id"])
                logger.info("job result expired (TTL): %s", job["id"])
            elif st in ("succeeded", "failed", "cancelled") and fin \
                    and now - fin > RECORD_RETENTION_SEC:
                evict.append(job["id"])
        for jid in evict:
            STORE.jobs.pop(jid, None)
    # 孤児 dir (再起動で記録が消えた残骸など) は一定時間後に削除
    try:
        known = set(STORE.jobs.keys())
        for name in os.listdir(JOBS_DIR):
            path = os.path.join(JOBS_DIR, name)
            if name in known or not os.path.isdir(path):
                continue
            if now - os.path.getmtime(path) > ORPHAN_MIN_AGE_SEC:
                shutil.rmtree(path, ignore_errors=True)
                logger.info("orphan job dir removed: %s", name)
    except OSError:
        pass


def _sweeper_loop():
    while True:
        time.sleep(30)
        try:
            _sweep_once()
        except Exception:
            logger.error("sweeper error\n%s", traceback.format_exc())


def _startup_cleanup():
    """起動直後: 記録はメモリ上だけなので、残っている job dir は全て孤児。"""
    try:
        names = os.listdir(JOBS_DIR)
    except OSError:
        return
    for name in names:
        path = os.path.join(JOBS_DIR, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
    if names:
        logger.info("startup cleanup: removed %d leftover job dirs", len(names))


# ---------- multipart (ストリーミング) ----------

class MultipartParser:
    """multipart/form-data をストリーミングで解釈する最小パーサ。

    コールバック: on_field(name, value), on_file_start(filename),
    on_file_data(bytes), on_file_end()
    """

    def __init__(self, boundary):
        self.boundary = b"--" + boundary
        self.needle = b"\r\n" + self.boundary
        self.buf = bytearray()
        self.state = "preamble"  # preamble/headers/content/after_boundary/done
        self.part_name = None
        self.part_is_file = False
        self.field_buf = bytearray()
        self.on_field = None
        self.on_file_start = None
        self.on_file_data = None
        self.on_file_end = None

    def feed(self, data):
        self.buf += data
        self._pump(final=False)

    def finish(self):
        self._pump(final=True)
        if self.state != "done":
            raise ValueError("multipart body が途中で終わっています")

    def _pump(self, final):
        while True:
            if self.state == "preamble":
                idx = self.buf.find(self.boundary)
                if idx < 0:
                    keep = len(self.boundary) + 2
                    if len(self.buf) > keep:
                        del self.buf[:len(self.buf) - keep]
                    return
                end = idx + len(self.boundary)
                if len(self.buf) < end + 2:
                    if final:
                        self.state = "done"
                        return
                    return
                two = bytes(self.buf[end:end + 2])
                del self.buf[:end + 2]
                if two == b"--":
                    self.state = "done"
                    self.buf.clear()
                    return
                self.state = "headers"
            elif self.state == "headers":
                idx = self.buf.find(b"\r\n\r\n")
                if idx < 0:
                    if len(self.buf) > 65536:
                        raise ValueError("パートヘッダが大きすぎます")
                    return
                raw = bytes(self.buf[:idx])
                del self.buf[:idx + 4]
                self._begin_part(raw)
                self.state = "content"
            elif self.state == "content":
                idx = self.buf.find(self.needle)
                if idx < 0:
                    keep = len(self.needle) + 2
                    if len(self.buf) > keep:
                        emit = bytes(self.buf[:len(self.buf) - keep])
                        del self.buf[:len(self.buf) - keep]
                        self._emit(emit)
                    return
                emit = bytes(self.buf[:idx])
                del self.buf[:idx + len(self.needle)]
                if emit:
                    self._emit(emit)
                self._end_part()
                self.state = "after_boundary"
            elif self.state == "after_boundary":
                if len(self.buf) < 2:
                    if final:
                        self.state = "done"
                    return
                two = bytes(self.buf[:2])
                del self.buf[:2]
                if two == b"--":
                    self.state = "done"
                    self.buf.clear()
                    return
                self.state = "headers"
            else:  # done
                self.buf.clear()
                return

    def _begin_part(self, raw_headers):
        headers = raw_headers.decode("utf-8", "replace")
        disp = ""
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line.split(":", 1)[1].strip()
        params = {}
        for piece in disp.split(";")[1:]:
            piece = piece.strip()
            if "=" in piece:
                k, _, v = piece.partition("=")
                params[k.strip().lower()] = v.strip().strip('"')
        self.part_name = params.get("name", "")
        self.part_is_file = "filename" in params
        self.field_buf = bytearray()
        if self.part_is_file and self.on_file_start:
            self.on_file_start(params.get("filename") or "upload")

    def _emit(self, data):
        if self.part_is_file:
            if self.on_file_data:
                self.on_file_data(data)
        else:
            self.field_buf += data

    def _end_part(self):
        if self.part_is_file:
            if self.on_file_end:
                self.on_file_end()
        elif self.on_field:
            self.on_field(self.part_name,
                          self.field_buf.decode("utf-8", "replace"))


# ---------- HTTP ハンドラ ----------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "VoiceSepServer/" + SERVER_VERSION

    # --- 共通 ---
    def log_message(self, fmt, *args):
        logger.debug("http: " + fmt, *args)

    def _send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        # 1 リクエスト 1 コネクションにする (アップロード途中でのエラー応答時に
        # 残りのボディを次のリクエストと誤認しないため)
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, err):
        self._send_json(err.http_status,
                        {"error": {"code": err.code, "message": err.message}})

    def _check_auth(self):
        if not API_TOKEN:
            return
        auth = self.headers.get("Authorization") or ""
        import hmac
        if not hmac.compare_digest(auth, "Bearer " + API_TOKEN):
            raise ApiError(401, "unauthorized", "認証が必要です")

    def _iter_body(self):
        """リクエストボディをチャンクで返す (Content-Length / chunked 両対応)。"""
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            while True:
                line = self.rfile.readline(65537)
                if not line:
                    return
                size = int(line.strip().split(b";")[0], 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65537)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    return
                remaining = size
                while remaining > 0:
                    data = self.rfile.read(min(65536, remaining))
                    if not data:
                        return
                    remaining -= len(data)
                    yield data
                self.rfile.read(2)
        else:
            remaining = int(self.headers.get("Content-Length") or 0)
            while remaining > 0:
                data = self.rfile.read(min(65536, remaining))
                if not data:
                    return
                remaining -= len(data)
                yield data

    # --- ルーティング ---
    def do_GET(self):
        try:
            self._route_get()
        except ApiError as e:
            self._send_error(e)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logger.error("GET crashed\n%s", traceback.format_exc())
            try:
                self._send_error(ApiError(500, "internal_error",
                                          "サーバー内部でエラーが発生しました"))
            except Exception:
                pass

    def do_POST(self):
        try:
            self._route_post()
        except ApiError as e:
            self._send_error(e)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logger.error("POST crashed\n%s", traceback.format_exc())
            try:
                self._send_error(ApiError(500, "internal_error",
                                          "サーバー内部でエラーが発生しました"))
            except Exception:
                pass

    def do_DELETE(self):
        try:
            self._route_delete()
        except ApiError as e:
            self._send_error(e)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logger.error("DELETE crashed\n%s", traceback.format_exc())

    def _route_get(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, {
                "ok": True,
                "version": SERVER_VERSION,
                "model_loaded": SESSION is not None,
                "queue": STORE.queue_payload(),
            })
            return
        if path == "/":
            self._send_json(200, {"service": "VoiceSep-server",
                                  "version": SERVER_VERSION})
            return
        self._check_auth()
        if path == "/v1/queue":
            self._send_json(200, STORE.queue_payload())
            return
        parts = path.split("/")
        # /v1/separate/jobs/{id} と /v1/separate/jobs/{id}/result
        if len(parts) in (5, 6) and parts[1:4] == ["v1", "separate", "jobs"]:
            job_id = parts[4]
            with STORE.lock:
                job = STORE.jobs.get(job_id)
                payload = STORE.payload(job) if job else None
            if job is None:
                raise ApiError(404, "job_not_found", "ジョブが見つかりません")
            if len(parts) == 5:
                self._send_json(200, payload)
                return
            if parts[5] == "result":
                self._send_result(job)
                return
        raise ApiError(404, "not_found", "パスが見つかりません")

    def _send_result(self, job):
        if job["status"] != "succeeded":
            raise ApiError(409, "job_not_finished", "まだ処理が終わっていません")
        result_path = job.get("result_path")
        if not result_path or not os.path.exists(result_path):
            raise ApiError(409, "result_unavailable",
                           "結果ファイルは既に削除されました")
        size = os.path.getsize(result_path)
        self.send_response(200)
        self.send_header("Content-Type",
                         FORMAT_CONTENT_TYPES.get(job["format"],
                                                  "application/octet-stream"))
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition",
                         'attachment; filename="result.%s"' % job["format"])
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        with open(result_path, "rb") as f:
            while True:
                data = f.read(256 * 1024)
                if not data:
                    break
                self.wfile.write(data)
        # ダウンロード成功 → 結果ファイルは即削除する
        try:
            os.remove(result_path)
        except OSError:
            pass
        shutil.rmtree(job["dir"], ignore_errors=True)
        with STORE.lock:
            job["downloaded"] = True
            job["result_path"] = None
        logger.info("job result downloaded & deleted: %s", job["id"])

    def _route_post(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/v1/separate/jobs":
            raise ApiError(404, "not_found", "パスが見つかりません")
        self._check_auth()
        ctype = self.headers.get("Content-Type") or ""
        if "multipart/form-data" not in ctype or "boundary=" not in ctype:
            raise ApiError(400, "invalid_parameter",
                           "multipart/form-data で送信してください")
        boundary = ctype.split("boundary=", 1)[1].strip().strip('"')
        clen = self.headers.get("Content-Length")
        if clen is not None and int(clen) > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise ApiError(413, "file_too_large", "ファイルが大きすぎます")

        job_id = "sep_" + uuid.uuid4().hex
        job_dir = _job_dir(job_id)
        os.makedirs(job_dir, exist_ok=True)
        fields = {}
        state = {"file_seen": False, "too_large": False, "total": 0}
        fh = {"f": None}

        job = {
            "id": job_id, "status": "queued", "progress": 0,
            "type": None, "output": None, "format": "mp4",
            "created_at": time.time(), "started_at": None,
            "finished_at": None, "error": None,
            "dir": job_dir, "input_path": os.path.join(job_dir, "input.bin"),
            "result_path": None, "result_size": None,
            "downloaded": False, "cancel_requested": False, "proc": None,
        }

        parser = MultipartParser(boundary.encode("utf-8", "replace"))
        parser.on_field = lambda name, value: fields.__setitem__(name, value)

        def on_file_start(filename):
            state["file_seen"] = True
            ext = os.path.splitext(filename or "")[1].lower()
            if not ext or len(ext) > 6:
                ext = ".bin"
            job["input_path"] = os.path.join(job_dir, "input" + ext)
            fh["f"] = open(job["input_path"], "wb")

        def on_file_data(data):
            state["total"] += len(data)
            if state["total"] > MAX_UPLOAD_BYTES:
                state["too_large"] = True
                return  # 捨てながら最後まで読む (応答を返すため)
            if fh["f"] is not None:
                fh["f"].write(data)

        def on_file_end():
            if fh["f"] is not None:
                fh["f"].close()
                fh["f"] = None

        parser.on_file_start = on_file_start
        parser.on_file_data = on_file_data
        parser.on_file_end = on_file_end

        try:
            for chunk in self._iter_body():
                state["total_body"] = state.get("total_body", 0) + len(chunk)
                parser.feed(chunk)
            parser.finish()
        except Exception as e:
            if fh["f"] is not None:
                fh["f"].close()
            shutil.rmtree(job_dir, ignore_errors=True)
            raise ApiError(400, "invalid_parameter",
                           f"アップロードの解析に失敗しました: {e}")
        if fh["f"] is not None:
            fh["f"].close()

        def fail(err):
            shutil.rmtree(job_dir, ignore_errors=True)
            raise err

        if state["too_large"]:
            fail(ApiError(413, "file_too_large", "ファイルが大きすぎます"))
        if not state["file_seen"] or not os.path.exists(job["input_path"]) \
                or os.path.getsize(job["input_path"]) == 0:
            fail(ApiError(400, "invalid_parameter", "file が必要です"))
        job["type"] = (fields.get("type") or "").strip()
        job["output"] = (fields.get("output") or "").strip()
        job["format"] = (fields.get("format") or "mp4").strip()
        if job["type"] not in VALID_TYPES:
            fail(ApiError(400, "invalid_parameter",
                          "type は music か speech を指定してください"))
        if job["output"] not in VALID_OUTPUTS:
            fail(ApiError(400, "invalid_parameter",
                          "output は vocals か no_vocals を指定してください"))
        if job["format"] not in VALID_FORMATS:
            fail(ApiError(400, "invalid_parameter",
                          "format は mp4 か wav か mp3 を指定してください"))
        if MAX_DURATION_SEC > 0:
            dur = _probe_duration(job["input_path"])
            if dur is None:
                fail(ApiError(400, "invalid_parameter",
                              "メディアファイルとして読み取れませんでした"))
            if dur > MAX_DURATION_SEC:
                fail(ApiError(400, "invalid_parameter",
                              "ファイルが長すぎます（上限は約 %d 分です）"
                              % int(MAX_DURATION_SEC // 60)))

        with STORE.cond:
            waiting = len(STORE.queue) + (1 if STORE.processing_id else 0)
            if waiting >= MAX_QUEUE:
                fail(ApiError(429, "queue_full",
                              "混雑しています。しばらく待ってからお試しください"))
            STORE.jobs[job_id] = job
            STORE.queue.append(job_id)
            payload = STORE.payload(job)
            STORE.cond.notify_all()
        logger.info("job created: %s type=%s output=%s format=%s bytes=%d",
                    job_id, job["type"], job["output"], job["format"],
                    os.path.getsize(job["input_path"]))
        self._send_json(202, payload)

    def _route_delete(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        self._check_auth()
        parts = path.split("/")
        if len(parts) == 5 and parts[1:4] == ["v1", "separate", "jobs"]:
            job_id = parts[4]
            with STORE.cond:
                job = STORE.jobs.get(job_id)
                if job is None:
                    raise ApiError(404, "job_not_found",
                                   "ジョブが見つかりません")
                status = job["status"]
                if status == "queued":
                    try:
                        STORE.queue.remove(job_id)
                    except ValueError:
                        pass
                    job["status"] = "cancelled"
                    job["finished_at"] = time.time()
                    _remove_job_files(job)
                    logger.info("job cancelled (queued): %s", job_id)
                elif status == "running":
                    job["cancel_requested"] = True
                    proc = job.get("proc")
                    if proc is not None:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    logger.info("job cancel requested (running): %s", job_id)
            self._send_json(200, {"job_id": job_id, "status": "cancelled"})
            return
        raise ApiError(404, "not_found", "パスが見つかりません")


def main():
    _startup_cleanup()
    _load_session()
    threading.Thread(target=_worker_loop, daemon=True,
                     name="voicesep-worker").start()
    threading.Thread(target=_sweeper_loop, daemon=True,
                     name="voicesep-sweeper").start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    logger.info("VoiceSep-server %s listening on %s:%d "
                "(data=%s, token=%s, result_ttl=%.0fs, max_upload=%dMB, "
                "max_duration=%.0fs, max_queue=%d)",
                SERVER_VERSION, HOST, PORT, DATA_DIR,
                "set" if API_TOKEN else "unset", RESULT_TTL_SEC,
                MAX_UPLOAD_BYTES // (1024 * 1024), MAX_DURATION_SEC, MAX_QUEUE)
    if not API_TOKEN:
        logger.warning("VOICESEP_API_TOKEN が未設定です。"
                       "ネットワークに公開する場合は必ず設定してください")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
