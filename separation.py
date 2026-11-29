#!/usr/bin/env python3
"""Kim Vocal 2 (MDX-Net, ONNX) の分離コア。

Android アプリ VoiceSep の ai-test/test_separation.py で検証済みの
UVR 互換処理をそのまま移植したもの (DSP を再発明しない):

  - STFT: n_fft=7680, hop=1024, periodic Hann, center 反射パディング
    (torch.stft 互換)
  - モデル入力: [1, 4, 3072, 256] = [L実部, L虚部, R実部, R虚部]、
    周波数 bin は先頭 3072 のみ、先頭 3 bin はゼロにする (UVR 準拠)
  - チャンク生成単位 GEN=253440 サンプル、前後 TRIM=3840 の文脈付き
  - 一次ステム = ボーカル、二次ステム = mix - 1.009 * ボーカル (compensate)

参照実装との等価性について: 参照 demix() はパディング済み全体へ
チャンク毎に上書き代入するが、後続チャンクに上書きされず最終結果に
残るのは各チャンクの先頭 GEN サンプルだけである。ここではチャンク毎に
先頭 GEN サンプルだけを出力へ書き込むため数学的に同一の結果になり、
メモリ使用量は「出力配列 (float32 ステレオ) + 1 チャンク分」に抑えられる。
等価性は TESTING.md 記載の方法で参照実装と突き合わせて検証済み。
"""
import wave

import numpy as np
import onnxruntime as ort

SR = 44100
N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
COMPENSATE = 1.009
TRIM = N_FFT // 2                    # 3840
CHUNK = HOP * (DIM_T - 1)            # 261120
GEN = CHUNK - 2 * TRIM               # 253440


class SeparationCancelled(Exception):
    """キャンセル要求で分離を中断するときに送出する。"""


def _periodic_hann(n):
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


WIN = _periodic_hann(N_FFT)


def stft(x):
    """x: (samples,) -> complex spec (bins, frames), torch.stft(center=True) 互換"""
    padded = np.pad(x, TRIM, mode="reflect")
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_frames]
    spec = np.fft.rfft(frames * WIN, axis=1)  # (frames, bins)
    return spec.T  # (bins, frames)


def istft(spec, length):
    """spec: (bins, frames) complex -> waveform of given length"""
    n_frames = spec.shape[1]
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=1) * WIN  # (frames, N_FFT)
    padded_len = length + 2 * TRIM
    out = np.zeros(padded_len)
    env = np.zeros(padded_len)
    for i in range(n_frames):
        s = i * HOP
        out[s:s + N_FFT] += frames[i]
        env[s:s + N_FFT] += WIN ** 2
    nz = env > 1e-10
    out[nz] /= env[nz]
    return out[TRIM:TRIM + length]


def create_session(model_path, intra_op_threads=0):
    """ONNX セッションを作る。intra_op_threads=0 は全コア (ORT 既定)。"""
    opts = ort.SessionOptions()
    if intra_op_threads and intra_op_threads > 0:
        opts.intra_op_num_threads = int(intra_op_threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def demix_vocals(session, mix, on_progress=None, is_cancelled=None):
    """mix: float32 (2, samples) -> ボーカルステム float32 (2, samples)

    on_progress(done_chunks, total_chunks) をチャンク毎に呼ぶ。
    is_cancelled() が True を返したら SeparationCancelled を送出する。
    """
    n = mix.shape[1]
    pad = GEN - (n % GEN) if n % GEN != 0 else GEN
    n_chunks = (n + pad) // GEN
    out = np.zeros((2, n), dtype=np.float32)
    for c in range(n_chunks):
        if is_cancelled is not None and is_cancelled():
            raise SeparationCancelled()
        # 参照実装のパディング済み配列 mix_p におけるチャンク範囲を、
        # 元の mix の座標に直して切り出す (範囲外はゼロ)。
        s = c * GEN - TRIM
        chunk = np.zeros((2, CHUNK), dtype=np.float32)
        lo = max(0, s)
        hi = min(n, s + CHUNK)
        if hi > lo:
            chunk[:, lo - s:hi - s] = mix[:, lo:hi]
        inp = np.zeros((1, 4, DIM_F, DIM_T), dtype=np.float32)
        for ch in range(2):
            spec = stft(chunk[ch].astype(np.float64))
            inp[0, ch * 2] = spec.real[:DIM_F]
            inp[0, ch * 2 + 1] = spec.imag[:DIM_F]
        inp[:, :, :3, :] = 0.0
        pred = session.run(None, {"input": inp})[0][0]  # (4, 3072, 256)
        # 最終結果に残るのは各チャンクの先頭 GEN サンプルだけ (参照実装と等価)
        d0 = c * GEN - TRIM
        d1 = d0 + GEN
        o_lo = max(0, d0)
        o_hi = min(n, d1)
        for ch in range(2):
            full = np.zeros((N_FFT // 2 + 1, DIM_T), dtype=np.complex128)
            full[:DIM_F] = pred[ch * 2] + 1j * pred[ch * 2 + 1]
            wave_out = istft(full, CHUNK)
            if o_hi > o_lo:
                out[ch, o_lo:o_hi] = wave_out[:GEN][o_lo - d0:o_hi - d0]
        if on_progress is not None:
            on_progress(c + 1, n_chunks)
    return out


def separate_stem(session, mix, output_mode, on_progress=None, is_cancelled=None):
    """output_mode: 'vocals' (声だけ残す) | 'no_vocals' (声だけ消す)"""
    vocals = demix_vocals(session, mix, on_progress, is_cancelled)
    if output_mode == "vocals":
        return vocals
    return mix - vocals * COMPENSATE


# ---------- WAV 入出力 (16bit PCM 専用、標準ライブラリのみ) ----------

def read_wav_pcm16(path):
    """WAV を読み、float32 (2, samples) と サンプルレートを返す。

    モノラルは左右へ複製する (アプリ側と同じ挙動で、無音化しない)。
    """
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        if sw != 2:
            raise ValueError(f"16bit PCM WAV のみ対応です (sampwidth={sw})")
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 1:
        mono = a.reshape(-1)
        return np.stack([mono, mono]).astype(np.float32), sr
    if ch == 2:
        return a.reshape(-1, 2).T.copy(), sr
    raise ValueError(f"1ch / 2ch のみ対応です (channels={ch})")


def write_wav_pcm16(path, mix, sr=SR):
    """float32 (2, samples) を 16bit PCM WAV に書く。"""
    clipped = np.clip(mix, -1.0, 1.0)
    inter = (clipped.T * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(inter.tobytes())
