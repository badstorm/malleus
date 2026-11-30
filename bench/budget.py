#!/usr/bin/env python3
"""Per-family split of a decode/verify trace (rocprofv3 --kernel-trace --output-format csv).

    bench/budget.py <trace prefix>

Groups kernel dispatches into the families of #172 and prints ms and share, together with the number of
serial (t = 1) and verify (t = 6) forwards, derived from the DeltaNet merged GEMV (one launch a layer a
forward: 36 a forward) which stays on the GEMV in both paths.
"""
import collections
import csv
import glob
import sys

FAMILIES = [
    ("dense gemv/d16", ("gemv_mls4", "gemm_mls4", "hadamard128")),
    ("moe", ("moe_",)),
    ("attention", ("attention_", "kv_", "idx_", "rotary", "rope", "mrope")),
    ("deltanet", ("deltanet_", "kda_", "conv_", "scan")),
    ("hyper-connections", ("hc_",)),
    ("prefill gemm/quant", ("gemm_i8", "gemm_w4", "gemm_w8", "rot_quant", "quant_rows", "moe_i8", "moe_w4a8")),
    ("other", ()),
]


def family(name):
    for label, prefixes in FAMILIES:
        if not prefixes:
            return label
        if any(name.startswith(p) for p in prefixes):
            return label
    return "other"


def main(prefix):
    tot = collections.Counter()
    count = collections.Counter()
    total = 0.0
    for f in glob.glob(prefix + "*kernel_trace*.csv"):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row.get("Kind") != "KERNEL_DISPATCH":
                    continue
                k = row["Kernel_Name"]
                us = (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e3
                fam = family(k)
                # The prefill's own GEMMs and quantizers are not part of the decode budget.
                if fam == "prefill gemm/quant":
                    continue
                tot[fam] += us
                total += us
                count[k] += 1
    print(f"decode kernels {sum(count.values())}, {total / 1e3:.1f} ms")
    for fam, us in tot.most_common():
        print(f"  {fam:20s} {us / 1e3:8.2f} ms  {100 * us / total:5.1f} %")
    for k in ("gemv_mls4_m6", "gemv_mls4_m1", "gemm_mls4_d16"):
        print(f"  {k:20s} {count[k]:6d} launches")


if __name__ == "__main__":
    main(sys.argv[1])
