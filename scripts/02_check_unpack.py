#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from inkling2_exl3 import unpack


def runtime_matvec(raw, which, expert, x):
    """x @ W_e.T via the real runtime path: QuantizedSwitchLinear gather_qmm."""
    import mlx.core as mx
    from mlx_lm.layers.moe import QuantizedSwitchLinear

    in_f = unpack.IN_FEATURES[which]
    out_f = unpack.OUT_FEATURES[which]
    _, w_shape, w_bytes = raw[""]
    _, s_shape, s_bytes = raw["_scale"]
    group = in_f // s_shape[-1]
    bits = (w_shape[-1] * 8) // in_f
    mode = unpack._MODES[(bits, group)]
    has_gs = raw["_amax"] is not None
    mod = QuantizedSwitchLinear(
        in_f, out_f, w_shape[0], bias=False, group_size=group,
        bits=bits, mode=mode, global_scale=has_gs,
    )
    mod.weight = mx.array(np.frombuffer(w_bytes, np.uint8).reshape(w_shape)).view(mx.uint32)
    mod.scales = mx.array(np.frombuffer(s_bytes, np.uint8).reshape(s_shape))
    if has_gs:
        mod.global_scale = mx.array(
            unpack._global_scale_np(raw["_amax"][2], raw["_outer_scale_denominator"][2]))
    mod.freeze()
    xx = mx.array(x[:, None, :])
    return np.array(mod(xx, indices=mx.array([expert]))[:, 0, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    identical = True
    for layer in (0, 10, 19, 20, 23):
        for which in ("w13", "w2"):
            raw = unpack.expert_raw(args.model_dir, layer, which)
            in_f = unpack.IN_FEATURES[which]
            Wa = unpack.dequant_runtime(raw, in_f)
            Wb = unpack.dequant_numpy(raw, in_f)
            x = rng.standard_normal((64, in_f), dtype=np.float32).astype(np.float32)
            for expert in (0, 63, 127):
                a, b = Wa[expert], Wb[expert]
                bit_ident = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
                identical &= bit_ident
                row = {
                    "layer": layer, "which": which, "expert": expert,
                    "bit_identical": bit_ident,
                    "max_abs_diff": float(np.abs(a - b).max()),
                    "n_unequal": int((a != b).sum()),
                }
                if not bit_ident:
                    idx = np.unravel_index(np.argmax(a != b), a.shape)
                    row["first_diff"] = {
                        "index": [int(i) for i in idx], "a": float(a[idx]), "b": float(b[idx]),
                        "a_hex": hex(a.view(np.uint32)[idx]),
                        "b_hex": hex(b.view(np.uint32)[idx]),
                    }
                ya = runtime_matvec(raw, which, expert, x)
                yb = x @ b.T
                err = np.abs(ya - yb)
                rel = err / np.maximum(np.abs(yb), 1e-30)
                row["forward"] = {
                    "max_abs_err": float(err.max()),
                    "max_rel_err": float(rel.max()),
                    "out_shape": list(ya.shape),
                }
                rows.append(row)
                print(f"L{layer} {which} e{expert}: ident={bit_ident} "
                      f"maxdiff={row['max_abs_diff']:.3e} fwd_rel={row['forward']['max_rel_err']:.3e}")

    out = {
        "model_dir": args.model_dir,
        "layers": [0, 10, 19, 20, 23],
        "experts": [0, 63, 127],
        "gate": "A and B bit-identical float32 on every sampled matrix",
        "gate_passed": bool(identical),
        "rows": rows,
    }
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2))
    print(f"gate_passed={identical} wrote {op}")


if __name__ == "__main__":
    main()
