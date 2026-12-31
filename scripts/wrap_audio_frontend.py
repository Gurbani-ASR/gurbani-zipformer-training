#!/usr/bin/env python3
"""wrap_audio_frontend.py <in.onnx> <out.onnx>

Puts the log-mel front-end inside an IndicConformer-pa CTC ONNX (v3/v4/v5
`onnx-pa-only` exports), so the file takes raw audio:

    in : audio [1, samples] float32 16 kHz, audio_len [1] int64
    out: log_probs [1, frames, 257] (blank = 256), out_len [1] int64

The front-end is the usual one for this model (torchaudio
MelSpectrogram n_fft 512, win 400 hann, hop 160, 80 slaney mels, power 2,
centre/reflect padding; log(x + 2^-24); per-feature mean/std over time,
ddof 1). The STFT is a strided convolution with cos/sin kernels, so it runs on
any onnxruntime. One utterance per call (batch 1).
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SR, N_FFT, WIN, HOP, N_MELS = 16000, 512, 400, 160, 80
LOG_EPS = 2.0 ** -24


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank() -> np.ndarray:
    """torchaudio.functional.melscale_fbanks(..., norm='slaney', mel_scale='slaney')."""
    n_freqs = N_FFT // 2 + 1
    all_freqs = np.linspace(0, SR // 2, n_freqs)
    m_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(SR / 2), N_MELS + 2)
    f_pts = _mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2 : N_MELS + 2] - f_pts[:N_MELS])
    return (fb * enorm[None, :]).astype(np.float32)  # [n_freqs, n_mels]


def _window() -> np.ndarray:
    n = np.arange(WIN)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * n / WIN)  # periodic hann (torch default)
    pad = (N_FFT - WIN) // 2
    return np.pad(w, (pad, N_FFT - WIN - pad)).astype(np.float32)


def frontend_nodes():
    nb = N_FFT // 2 + 1
    w = _window().astype(np.float64)
    n = np.arange(N_FFT)
    k = np.arange(nb)[:, None]
    cos = (np.cos(2 * np.pi * k * n / N_FFT) * w).astype(np.float32)
    sin = (-np.sin(2 * np.pi * k * n / N_FFT) * w).astype(np.float32)
    kern = np.concatenate([cos, sin])[:, None, :]                    # [514, 1, 512]
    inits = [
        numpy_helper.from_array(kern, "fe_dft"),
        numpy_helper.from_array(mel_filterbank().T.copy(), "fe_mel"),  # [80, 257]
        numpy_helper.from_array(np.array([0, N_FFT // 2, 0, N_FFT // 2], np.int64), "fe_pads"),
        numpy_helper.from_array(np.array([1], np.int64), "fe_ax1"),
        numpy_helper.from_array(np.array([nb], np.int64), "fe_nb"),
        numpy_helper.from_array(np.array([2 * nb], np.int64), "fe_2nb"),
        numpy_helper.from_array(np.array([0], np.int64), "fe_zero"),
        numpy_helper.from_array(np.array(LOG_EPS, np.float32), "fe_eps"),
        numpy_helper.from_array(np.array(1.0, np.float32), "fe_one"),
        numpy_helper.from_array(np.array(1e-5, np.float32), "fe_stdmin"),
        numpy_helper.from_array(np.array([2], np.int64), "fe_ax2"),
    ]
    N = helper.make_node
    nodes = [
        N("Pad", ["audio", "fe_pads"], ["fe_padded"], mode="reflect"),
        N("Unsqueeze", ["fe_padded", "fe_ax1"], ["fe_x"]),                       # [1, 1, S]
        N("Conv", ["fe_x", "fe_dft"], ["fe_spec"], strides=[HOP], kernel_shape=[N_FFT]),  # [1, 514, T]
        N("Slice", ["fe_spec", "fe_zero", "fe_nb", "fe_ax1"], ["fe_re"]),
        N("Slice", ["fe_spec", "fe_nb", "fe_2nb", "fe_ax1"], ["fe_im"]),
        N("Mul", ["fe_re", "fe_re"], ["fe_re2"]),
        N("Mul", ["fe_im", "fe_im"], ["fe_im2"]),
        N("Add", ["fe_re2", "fe_im2"], ["fe_pow"]),                              # [1, 257, T]
        N("MatMul", ["fe_mel", "fe_pow"], ["fe_melspec"]),                       # [1, 80, T]
        N("Add", ["fe_melspec", "fe_eps"], ["fe_meleps"]),
        N("Log", ["fe_meleps"], ["fe_log"]),
        N("ReduceMean", ["fe_log"], ["fe_mean"], axes=[2], keepdims=1),   # opset 17: axes is an attribute
        N("Sub", ["fe_log", "fe_mean"], ["fe_c"]),
        N("Mul", ["fe_c", "fe_c"], ["fe_c2"]),
        N("ReduceSum", ["fe_c2", "fe_ax2"], ["fe_ss"], keepdims=1),
        N("Shape", ["fe_log"], ["fe_shape"], start=2, end=3),                   # [T]
        N("Cast", ["fe_shape"], ["fe_tf"], to=TensorProto.FLOAT),
        N("Sub", ["fe_tf", "fe_one"], ["fe_tm1"]),
        N("Div", ["fe_ss", "fe_tm1"], ["fe_var"]),
        N("Sqrt", ["fe_var"], ["fe_std0"]),
        N("Max", ["fe_std0", "fe_stdmin"], ["fe_std"]),
        N("Div", ["fe_c", "fe_std"], ["audio_signal"]),                          # model input
        N("Identity", ["fe_shape"], ["length"]),                                 # model input
    ]
    return nodes, inits


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    nodes, inits = frontend_nodes()
    keep = [i for i in g.input if i.name not in ("audio_signal", "length")]
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "samples"]),
                    helper.make_tensor_value_info("audio_len", TensorProto.INT64, [1])] + keep)
    tail = [helper.make_node("Identity", ["logprobs"], ["log_probs"]),
            helper.make_node("Shape", ["logprobs"], ["out_len"], start=1, end=2)]
    all_nodes = nodes + list(g.node) + tail
    del g.node[:]
    g.node.extend(all_nodes)
    g.initializer.extend(inits)
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("log_probs", TensorProto.FLOAT, [1, "frames", 257]),
                     helper.make_tensor_value_info("out_len", TensorProto.INT64, [1])])
    # audio_len is accepted but unused: one utterance per call
    onnx.save(m, dst)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
