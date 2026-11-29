#!/usr/bin/env python3
"""VoiceSep-server のスモークテスト用クライアント。

使い方:
  python3 scripts/smoke_test.py <base_url> <file> [format] [output] [type]

例:
  python3 scripts/smoke_test.py http://127.0.0.1:8787 test.mp4 mp4 no_vocals music

ジョブを投稿し、状態をポーリングして、結果を result_out.<format> に保存する。
キュー情報 (jobs_ahead / queue_position) が返ればその都度表示する。
"""
import json
import os
import sys
import time
import urllib.request
import uuid

TOKEN = os.environ.get("VOICESEP_API_TOKEN", "")


def req(method, url, data=None, headers=None):
    r = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    if TOKEN:
        r.add_header("Authorization", "Bearer " + TOKEN)
    return urllib.request.urlopen(r, timeout=120)


def main():
    base = sys.argv[1].rstrip("/")
    path = sys.argv[2]
    fmt = sys.argv[3] if len(sys.argv) > 3 else "mp4"
    output = sys.argv[4] if len(sys.argv) > 4 else "no_vocals"
    ctype = sys.argv[5] if len(sys.argv) > 5 else "music"

    boundary = "SmokeTest-" + uuid.uuid4().hex
    body = b""

    def field(name, value):
        nonlocal body
        body += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                 % (boundary, name, value)).encode()

    field("type", ctype)
    field("output", output)
    field("format", fmt)
    with open(path, "rb") as f:
        file_bytes = f.read()
    body += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; "
             "filename=\"%s\"\r\nContent-Type: application/octet-stream\r\n\r\n"
             % (boundary, os.path.basename(path))).encode()
    body += file_bytes + ("\r\n--%s--\r\n" % boundary).encode()

    with req("POST", base + "/v1/separate/jobs", data=body,
             headers={"Content-Type": "multipart/form-data; boundary=" + boundary}) as r:
        created = json.loads(r.read())
    print("created:", created)
    job_id = created["job_id"]

    deadline = time.time() + 1800
    while True:
        with req("GET", f"{base}/v1/separate/jobs/{job_id}") as r:
            st = json.loads(r.read())
        print("status:", st)
        if st["status"] == "succeeded":
            break
        if st["status"] in ("failed", "cancelled"):
            print("FAILED:", st)
            return 1
        if time.time() > deadline:
            print("TIMEOUT")
            return 1
        time.sleep(2)

    out_path = "result_out." + fmt
    with req("GET", f"{base}/v1/separate/jobs/{job_id}/result") as r:
        data = r.read()
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"downloaded: {out_path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
