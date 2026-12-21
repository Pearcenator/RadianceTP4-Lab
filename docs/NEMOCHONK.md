# NemoChonk on Radiance: 4x RDNA4 TP4 (`gfx1201`)

This branch adds [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and NemoChonk-Flash-422B-A24B-Preview (architecture `mistrallarge5`) to Radiance. The converted Nano container and the draft files are at [gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance).

**Deployment target: four RDNA4 GPUs (4x Radeon AI PRO R9700, 32 GiB each, `gfx1201`) at TP4 with `tp-wire: exact`.** The shipped YAML presets, superopts and validation target TP4 only; TP1 and TP2 are community best-effort only and have no shipped presets or validation here.

What the branch adds, in `arch/mistrallarge5` and the kernel libraries:
- **The model:** GDP linear attention, sparse MQA with the lightning indexer, the latent MoE (MXFP4 routed experts, BF16 everything else, nothing re-quantised), the wide residual, the Pixtral vision tower, tool calls, and Mistral-native conversion (`rad-convert`).
- **TP4 tensor parallelism:** width-split routed experts across ranks, sharded dense FFN, shared expert, `ffn_latent_out` and MTP `eh_proj`, and fused wide-residual junctions using 4-rank `ar_wres_write_read_rmsnorm`, `ar_wres_write_read_rmsnorm_had_quant_i8g` and `relu2_clamped_had_quant_i8g`.
- **MTP speculative decoding:** coupled drafting with adaptive depth (`--draft-coupling on --draft-depth adaptive`), a frequency-ranked draft vocabulary (plugin option `draft-vocab`), and an int8 draft head from a weight sidecar (`--weight-sidecar`). Verification always uses the trunk's BF16 head, so output is unchanged.
- **Decode launches:** chained, with fused wide-residual junctions and single-queue `gfx1201` defaults.

## Serving

Ready-to-run YAML server presets validated with `radiance --check` are included under `configs/`:

- [`configs/tp4-nemochonk-nano-allvram.yaml`](../configs/tp4-nemochonk-nano-allvram.yaml) (4x 32 GB VRAM, `all_vram`, `131K` ctx, `spec=4`)
- [`configs/tp4-nemochonk-flash-256gib.yaml`](../configs/tp4-nemochonk-flash-256gib.yaml) (4x 32 GB VRAM + 256 GiB RAM, `262K` ctx, `16` seqs, `spec=3`)
- [`configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`](../configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) (4x 32 GB VRAM + 256 GiB RAM, `1M` max-model-len, `8` lanes, `kv-streaming: off` while SDSA sparse-KV streaming is unsupported, `spec=3`)
- [`configs/tp4-nemochonk-flash-128gib.yaml`](../configs/tp4-nemochonk-flash-128gib.yaml) (4x 32 GB VRAM + 128 GiB RAM, `131K` ctx, `8` seqs, `spec=3`)

Edit the `model:` and `draft-vocab:` paths in the preset before starting, then check and serve:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config configs/tp4-nemochonk-nano-allvram.yaml --check
build/bin/radiance --config configs/tp4-nemochonk-nano-allvram.yaml
```

## TP4 IQ8R-Head Container, Width-Split MoE & Flash 422B

For four-card `placement: all_vram` deployments (4x R9700, 128 GiB VRAM), `data/recipes/nemochonk-nano-iq8r-head-tp4.recipe` quantises the trunk and MTP block linears to rotated `IQ8R` (`w8a8` `fwht128`), uses rotated `group=128` on `*blk.*.gdp_out.weight` so `K / 4 = 384` divides cleanly at TP4, and quantises `output.weight` to `int8` (`group=128`), keeping the 512 native MXFP4 routed experts and Pixtral tower untouched (`54.93 GiB`, published with `nemochonk-draft-vocab.txt` at [Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD); `0.004457` nats median KLD, `94.25%` top-1 agreement vs the BF16-trunk container over 539 held-out positions).

Additional TP4 options and Flash 422B support:
- **Width-split routed experts (`expert-split=width|auto|ep`, default `auto` on quantised trunks):** slices all 512 experts across ranks along `expert_ff` (`1,024` columns/rank on Nano, parity-balanced 512-aligned `2,048 / 1,536` columns/rank on Flash `IQ3R-S`), removing `EP4` single-token rank skew (`+38.8%` decode and `+22.0%` prefill over `ep` on Flash 422B).
- **4-rank fused `IQ8R` junctions & sharded `fc2` / `eh_proj`:** 4-rank `ar_wres_write_read_rmsnorm` and `ar_wres_write_read_rmsnorm_had_quant_i8g`, fused `relu2_clamped_had_quant_i8g`, column-sharded `ffn_latent_out` folded into the junction collective (or `all_reduce2` when `fc2` is unsharded BF16), and row-sharded MTP `eh_proj` (`all_gather`).
- **Single-queue default on multi-rank `gfx1201` (`shortcut-overlap=auto|on|off`, `weight-prefetch=auto|on|off`, both default off under `auto`):** opening a second hardware AQL queue (`lane1`) on multi-rank `gfx1201` triggers RDNA4 MES multi-queue scheduling stalls (cutting Flash 422B `expert_tiered` decode from `138.4` to `59.2 tok/s` and causing intermittent `-34%` slow boots on Nano 95B `all_vram`). Both options remain available for explicit opt-in testing.
- **NemoChonk-Flash-422B-A24B-Preview:** `gdp.decay.lower_bound` (`-20.0`), `moe.router_bias_space = "logit"` (`sigmoid_logit`), runtime `5632 / 32 / 8` SDSA geometry, sequential Flash MTP (`mtp.shortcut_moe = false`), `RADIANCE_CALIB_ROWS_EXPERT` MXFP4 Hessian capture, and `IQ3R-S` trellis experts (`data/recipes/nemochonk-flash-iq3r-s.recipe`, published at [Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD): `176.27 GiB`, `0.009472` nats median KLD vs the native MXFP4 Tier-0 oracle, `300 / 300` bit-identical TP4 greedy determinism).

For a direct command line (equivalent to the Nano preset above):

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_PLUGIN_OPTIONS="{ mistrallarge5: { draft-vocab: /path/to/nemochonk-draft-vocab.txt, expert-split: width, shortcut-overlap: off, weight-prefetch: off } }"
build/bin/radiance --model nemochonk-nano-iq8r-head-tp4.rad \
  --tp 4 --tp-wire exact --kv-cache-dtype fp8 \
  --placement all_vram --embedding-placement vram \
  --max-num-seqs 16 --max-model-len 131072 --max-num-batched-tokens 8192 \
  --prefill-span 4 --prefill-span-first on --prefill-span-min 0 \
  --num-speculative-tokens 4 --draft-coupling on --draft-verify traversal \
  --draft-depth adaptive --draft-depth-load on --draft-depth-load-from 2 \
  --weight-prefetch off --reasoning-effort high --reasoning-effort-map medium=high,auto=high,xhigh=max
```

Measured 2026-12-18/19 on 4x AMD Radeon AI PRO R9700 (32 GiB, `gfx1201`, 210 W cap / `-70 mV`, BetterBench 0.6.1 corpus v1.0, 5 passes/category, temperature 1.0, cold prefix cache; Nano `spec=4`, Flash `spec=3`):

| Metric (4x R9700 TP4 @ 210 W, `tp-wire: exact`) | Nano 95B `IQ8R-Head` (`54.93 GiB`, `all_vram`) | Flash 422B `IQ3R-S` (`176.27 GiB`, `expert_tiered`) |
|---|---:|---:|
| Combined decode, single stream (tok/s, weighted median) | **319.2** | **138.4** |
| Category medians: `math` / `json` / `file edit` / `summarization` | **352.8** / **359.0** / **353.5** / **362.2** | **163.6** / **154.1** / **153.4** / **149.1** |
| Category medians: `code` / `reasoning` / `chat` / `prose` | **325.1** / **293.8** / **291.6** / **249.7** | **139.3** / **127.3** / **123.2** / **118.8** |
| Total throughput at `c1` / `c4` / `c8` / `c16` (32/32 OK each) | **294.9** / **694.8** / **861.8** / **998.7** (`938.5` / `1,059.8` @ `spec=3`) | **118.0** / **193.2** / **221.8** / **218.7** |
| Cold prefill at `8K` / `16K` / `32K` / `64K` (tok/s, median) | **9,924** / **10,011** / **9,848** / **9,279** | **3,112** / **3,097** / **3,174** / **3,405** |
| Time to first token, p50 / gap between stream updates, p99 | **41 ms** / **9.1 ms** | **127 ms** / **22.1 ms** |

Speculative decoding is lossless: the trunk verifies every drafted token with its own BF16 head, so greedy output is token-identical to `--num-speculative-tokens 0`.
