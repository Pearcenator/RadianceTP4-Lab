#!/usr/bin/env python3
# make-dspark-conf.py SHARD_OR_DIR OUT [--stage N]
#
# The DSpark confidence head of a DeepSeek-V4.1 checkpoint, folded for the host (--draft-confidence).
# Format and fold are John Ventura's (radiance-r9700, commit 9f83fe6), here with the stage found
# from the shard instead of fixed at mtp.2.
#
# model.py DSparkConfidenceHead: conf_logit = proj . cat(x, markov_embed(prev)), proj [1, dim+rank]
# stored bf16, computed in fp32; x = the last stage's pre-norm hidden row (the engine's persistent
# `dspark_head_x`), markov_embed = mtp.N.markov_head.embed[prev]. Out (little-endian f32 after a
# 16-byte magic + dims):  "DSPKCONF" u32 dim u32 vocab | w_h[dim] | cm[vocab]
# where cm[t] = proj[dim:] . embed[t]  (the markov half of the logit for every predecessor token).
# The head's own temperature is dropped: the engine calibrates the raw logit against outcomes.
#
# SHARD_OR_DIR: the safetensors shard that holds the tensors (the DeepSeek-V4.1-Flash-1214 build's is
# model-00046-of-00048.safetensors) or the model directory, whose shards are searched in order.
import glob, os, re, struct, sys

def main():
    args = [a for a in sys.argv[1:]]
    stage = None
    if "--stage" in args:
        i = args.index("--stage")
        stage = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        sys.exit(__doc__ or "usage: make-dspark-conf.py SHARD_OR_DIR OUT [--stage N]")
    src, out = args
    import torch
    from safetensors import safe_open
    shards = sorted(glob.glob(os.path.join(src, "*.safetensors"))) if os.path.isdir(src) else [src]
    found = None
    for shard in shards:
        with safe_open(shard, "pt") as f:
            keys = set(f.keys())
            st = sorted(int(m.group(1)) for k in keys
                        if (m := re.fullmatch(r"mtp\.(\d+)\.confidence_head\.proj\.weight", k)))
            if not st:
                continue
            n = stage if stage is not None else st[-1]
            kw, ke = f"mtp.{n}.confidence_head.proj.weight", f"mtp.{n}.markov_head.embed.weight"
            if kw in keys and ke in keys:
                found = (shard, n, f.get_tensor(kw).float(), f.get_tensor(ke).float())
                break
    if not found:
        sys.exit(f"no mtp.N.confidence_head.proj.weight + mtp.N.markov_head.embed.weight in {src}")
    shard, n, w, e = found
    rank = e.shape[1]
    dim = w.shape[1] - rank
    assert w.shape[0] == 1 and dim > 0, (w.shape, e.shape)
    wh = w[0, :dim].contiguous()
    wm = w[0, dim:].contiguous()
    cm = (e @ wm).contiguous()
    with open(out, "wb") as o:
        o.write(b"DSPKCONF" + struct.pack("<II", dim, e.shape[0]))
        o.write(wh.numpy().astype("<f4").tobytes())
        o.write(cm.numpy().astype("<f4").tobytes())
    print("stage", n, "shard", os.path.basename(shard), "dim", dim, "rank", rank, "vocab", e.shape[0],
          "|w_h|", float(wh.norm()), "|w_m|", float(wm.norm()), "cm mean/std", float(cm.mean()),
          float(cm.std()), "->", out)

main()
