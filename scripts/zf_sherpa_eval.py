"""Score the streaming ONNX export with sherpa-onnx (as on a phone): audio fed in 0.1 s pieces,
modified beam search 4, blank penalty 1.0. Same clips and text rule as the icefall scoring.
usage: python sherpa_eval.py ONNX_DIR SUFFIX(.onnx|.int8.onnx) OUT_JSON"""
import io, json, sys, time, unicodedata
from multiprocessing import get_context
import numpy as np, pyarrow.parquet as pq, soundfile as sf, kaldialign
from scipy.signal import resample_poly
D, SUF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
DIG = set("੦੧੨੩੪੫੬੭੮੯")
norm = lambda t: " ".join("".join(c for c in unicodedata.normalize("NFD", t) if c not in DIG).split())
SETS = {"dev": ("/data/eval-dev/data/dev-00000.parquet", {"2r4Jq-yNFD4": "kirtan", "flLNIJyGoYM": "sehaj", "1CLCZ222uRc": "nitnem"}),
        "test": ("/data/eval-test/data/test-00000.parquet", {"cANTWzO5P4Y": "kirtan", "lIXI85hmTqk": "sehaj", "4MVbSGKAzzM": "nitnem"})}
rec = None
def init():
    global rec
    import sherpa_onnx
    p = f"{D}/%s-epoch-15-avg-4-chunk-32-left-256{SUF}"
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(tokens=f"{D}/tokens.txt", encoder=p % "encoder", decoder=p % "decoder",
        joiner=p % "joiner", num_threads=1, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search",
        max_active_paths=4, blank_penalty=1.0)
def run(job):
    key, ab, ref = job
    a, sr = sf.read(io.BytesIO(ab), dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    if sr != 16000: a = resample_poly(a, 16000, sr).astype("float32")
    t0 = time.time(); s = rec.create_stream()
    for i in range(0, len(a), 1600):
        s.accept_waveform(16000, a[i:i + 1600])
        while rec.is_ready(s): rec.decode_stream(s)
    s.accept_waveform(16000, np.zeros(8000, dtype="float32")); s.input_finished()
    while rec.is_ready(s): rec.decode_stream(s)
    return key, ref, rec.get_result(s).strip(), len(a) / 16000, time.time() - t0
jobs = []
for split, (path, dom) in SETS.items():
    t = pq.read_table(path).to_pylist()
    for i, r in enumerate(t, 1):
        if split == "dev" and r.get("status", "good") != "good": continue
        d = float(r.get("duration_s") or 0); ref = norm(r.get("text") or "")
        if not ref or d < 0.4: continue
        name = dom[r["video_id"]]
        if d <= 30: jobs.append(((split, name, i), r["audio"]["bytes"], ref))
        if split == "test" and name == "kirtan": jobs.append(((split, "vocalcut", i), r["audio"]["bytes"], ref))
res = {}; aud = cpu = 0
with get_context("fork").Pool(8, initializer=init) as p:
    for (split, name, i), ref, hyp, dur, sec in p.imap_unordered(run, jobs, chunksize=4):
        k = f"{split}-{name}"; w = kaldialign.edit_distance(ref.split(), hyp.split()); c = kaldialign.edit_distance(list(ref), list(hyp))
        x = res.setdefault(k, [0, 0, 0, 0, 0]); x[0] += w["total"]; x[1] += len(ref.split()); x[2] += c["total"]; x[3] += len(ref); x[4] += 1
        aud += dur; cpu += sec
out = {k: dict(wer=round(100 * v[0] / v[1], 2), cer=round(100 * v[2] / v[3], 2), clips=v[4]) for k, v in sorted(res.items())}
out["realtime_factor_1_thread"] = round(cpu / aud, 4)
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out))
