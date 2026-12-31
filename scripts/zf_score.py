"""WER and CER from an icefall recogs file (ref=[...] / hyp=[...] lines). CER ignores spaces."""
import ast, sys
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
refs, hyps = {}, {}
for line in open(sys.argv[1]):
    cid, rest = line.split(":\t", 1)
    kind, val = rest.split("=", 1)
    (refs if kind == "ref" else hyps)[cid] = ast.literal_eval(val.strip())
we = wn = ce = cn = 0
for k in refs:
    r, h = refs[k], hyps.get(k, [])
    we += ed(r, h); wn += len(r)
    rc, hc = "".join(r), "".join(h)
    ce += ed(rc, hc); cn += len(rc)
print(f"clips {len(refs)}  WER {100*we/wn:.1f}%  CER {100*ce/cn:.1f}%")
