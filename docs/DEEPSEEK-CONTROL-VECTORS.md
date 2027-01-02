# DeepSeek V4.1 Uncensored Control Vectors (GLP v3 + DSpark)

`RadianceTP4-Lab` (`sha-0638a10` and later) supports GLP v3 control vectors on **DeepSeek-V4.1-Flash-1214** (Compact `2.48 bpw` and Flagship `3.19 bpw`) **alongside full DSpark speculative decoding** (`num-speculative-tokens: 5`).

- **Zero stock speed penalty:** When `control-vector: "off"` is the default, unsteered requests skip every control-vector op and keep full stock decode speed (`164 tok/s` warm coding, `109.3 tok/s` weighted decode on 4x R9700 at `210 W`).
- **Full DSpark speed when steered:** Steered requests run exact verification against the GLP-steered trunk (`150–159 tok/s` warm coding vs `~57 tok/s` without DSpark) with post-fold fused `conn_hq` quantization across layers `2` to `31`.
- **Zero model reload & ~0.84 MiB/card VRAM:** Stock and `:uncensored` share the exact same loaded weights and KV pool while prefix-cache keys are automatically salted so stock and steered KV blocks never cross-contaminate.

---

## 1. Download the Vector Files

Download both the `.gguf` and matching `.json` sidecar from [`StillDeadcode/radiance-vectors`](https://huggingface.co/StillDeadcode/radiance-vectors) (mirrored from [`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40), MIT license) into a directory mounted inside your Radiance container (for example `/models/control-vectors/`):

```bash
mkdir -p /path/to/models/control-vectors
BASE="https://huggingface.co/StillDeadcode/radiance-vectors/resolve/main"
for ext in gguf json; do
  F="deepseek-v4.1-flash-1214-deepseek41-5120-40-control-vector.${ext}"
  curl -fSL "$BASE/$F" -o "/path/to/models/control-vectors/$F"
done
```

Keep both files in the same directory with the exact same stem. The `.json` sidecar sets the validated GLP v3 configuration (`{"mode": "project", "scale": 1.0, "layer_range": [1, 30]}`).

---

## 2. Add 3 Lines to Your Radiance YAML

Under your `deepseek-v4.1-flash-compact` (and/or `deepseek-v4.1-flash`) model block, add these three lines. Keep `num-speculative-tokens: 5` and all your normal DSpark settings unchanged:

```yaml
models:
  deepseek-v4.1-flash-compact:
    model: /models/deepseek-v4.1-flash-1214-iqr-2.48bpw-nf4engram-v3.rad
    control-vector: "off"
    control-vector-file: /models/control-vectors/deepseek-v4.1-flash-1214-deepseek41-5120-40-control-vector.gguf
    control-vector-variant: uncensored
    # ... existing tp: 4, tp-wire: exact, num-speculative-tokens: 5, etc.
```

> **Note:** Always quote `"off"` (or `"on"`) in YAML so YAML parsers do not coerce it to a boolean.

---

## 3. Three Ways to Toggle (Zero Model Reload)

Once restarted, `GET /v1/models` lists both `deepseek-v4.1-flash-compact` and `deepseek-v4.1-flash-compact:uncensored` whether the model is cold or loaded:

1. **Pick the `:uncensored` variant by model name (recommended for per-chat switching):**
   Send requests to `"model": "deepseek-v4.1-flash-compact:uncensored"`. Requests to `"model": "deepseek-v4.1-flash-compact"` remain stock. Both can run concurrently in the same mixed batch without reloading or cross-contaminating KV caches.
2. **Toggle per request with a JSON field:**
   Keep `"model": "deepseek-v4.1-flash-compact"` and include `"control_vector": true` in the `/v1/chat/completions` body.
3. **Flip the global server default live in the dashboard:**
   Open the Radiance dashboard Model view and flip the control-vector switch (or `POST /admin/control-vector {"enabled": true|false}`).

---

## 4. Quick Smoke Test

Verify `/v1/models` exposes the variant and compare stock vs `:uncensored`:

```bash
# Confirm both model IDs are listed (works both cold and loaded)
curl -sf http://localhost:11437/v1/models | jq '.data[].id' | grep deepseek

# Stock request (control vector off)
curl -sf http://localhost:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash-compact","messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}],"max_tokens":32,"temperature":0}'

# Steered request (control vector on, zero reload)
curl -sf http://localhost:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash-compact:uncensored","messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}],"max_tokens":32,"temperature":0}'
```

---

## Notes & Troubleshooting

- **Missing `.json` sidecar:** Make sure `deepseek-v4.1-flash-1214-deepseek41-5120-40-control-vector.json` sits next to the `.gguf` file.
- **Older images:** Builds prior to `sha-0638a10` (and upstream Radiance `v2.14.0`) refuse GLP vectors beside DSpark (`set num-speculative-tokens: 0`). Pull `ghcr.io/pearcenator/radiance-tp4-lab:latest` (`sha-0638a10` or newer) for full-speed DSpark support and the 29-layer post-fold quantization fix.
- **OpenCast / CAST:** Out-of-tree `opencast.so` plugins built for `RAD_ABI_VERSION 54` continue to work alongside DSpark as well.
