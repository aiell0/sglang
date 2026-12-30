"""Parity of Inkling-2's fused AttnRes + RMSNorm kernel with the two-kernel path.

Each case compares the BF16 output of ``attn_res_rmsnorm`` with

- ``attn_res`` followed by ``rms_norm``, in BF16 ULPs. Both paths merge the
  sources with the same code, so only the rounding of the norm may differ.
- an FP64 torch reference, which also catches an error both kernels share.

Run on one CUDA GPU; the model uses the fused kernel everywhere but SM120:
    python test/manual/kernels/attention/check_inkling2_attn_res_rmsnorm.py
    python test/manual/kernels/attention/check_inkling2_attn_res_rmsnorm.py --quick

Every configuration JIT-compiles two or three kernels, so the full grid is slow
the first time; set SGLANG_CUTE_AOT_CACHE_DIR to keep them between runs.
"""

import argparse
import itertools
import sys

import msgspec
import torch

BF16, FP32 = torch.bfloat16, torch.float32
ATTN_RES_EPS = 1e-6  # fixed inside attn_res
NORM_EPS = 1e-6
TOKENS = (1, 7, 257, 2048)
# Rows skipped in front of every source, as the MoE input's row window does.
ROW_OFFSET = 3

MAX_ULP = 1
# FP32 norm rounding flips a BF16 result only next to a rounding boundary:
# about 1e-6 (relative error) * 2^8 (BF16 precision) of the elements, plus margin.
MAX_MISMATCH_RATE = 5e-3
# BF16 rounds to within 2^-8 relative, plus 25% margin; the absolute part covers
# FP32 error in elements where the sources cancel (rows are normalized to RMS 1).
REF_RTOL, REF_ATOL = 1.25 * 2**-8, 2e-5


class Case(msgspec.Struct, frozen=True, kw_only=True):
    width: int
    queries: int
    sources: int
    addend: bool
    normalize_values: bool
    weight_dtype: torch.dtype = BF16

    def __str__(self):
        return (
            f"D={self.width} Q={self.queries} N={self.sources} "
            f"addend={int(self.addend)} normalize={int(self.normalize_values)} "
            f"weight={str(self.weight_dtype).removeprefix('torch.')}"
        )


class Inputs(msgspec.Struct, frozen=True, kw_only=True):
    blocks: list[torch.Tensor]
    addend: torch.Tensor | None
    queries: torch.Tensor
    norm_weight: torch.Tensor


def build_cases(quick):
    # 4608 is Inkling-2's hidden size and the widest the model sends here. The
    # others cover different thread counts, vector sizes and per-thread tails.
    widths = (4608,) if quick else (4608, 1152, 1536, 2304, 3456)
    # 2 sources is the shortest input; 9 needs more sources than TMA stages.
    sources = (2, 5) if quick else (2, 5, 9)
    cases = [
        Case(width=d, queries=q, sources=n, addend=a, normalize_values=v)
        for d, q, n, a, v in itertools.product(
            widths, (1, 3), sources, (False, True), (False, True)
        )
    ]
    cases += [
        Case(
            width=4608,
            queries=q,
            sources=5,
            addend=a,
            normalize_values=True,
            weight_dtype=FP32,
        )
        for q, a in itertools.product((1, 3), (False, True))
    ]
    return cases


def make_inputs(case, tokens, *, device, generator):
    def randn(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    def source(scale):
        x = (randn(tokens + ROW_OFFSET, case.width) * scale).to(BF16)
        return x[ROW_OFFSET:]

    # Unequal source magnitudes make a wrong per-source statistic visible.
    blocks = [source(2.0 ** (i % 4 - 1)) for i in range(case.sources)]
    addend = source(0.5) if case.addend else None
    if tokens > 1:
        # An all-zero row leaves only the epsilons in both norms.
        for x in blocks + ([addend] if case.addend else []):
            x[tokens // 2] = 0
    # Distinct weights per query make a Q/K/V mix-up visible.
    weight = 0.5 + torch.rand(
        case.queries, case.width, device=device, generator=generator
    )
    return Inputs(
        blocks=blocks,
        addend=addend,
        queries=randn(case.queries, case.width) * case.width**-0.5,
        norm_weight=weight.to(case.weight_dtype),
    )


def reference(case, inputs):
    x = torch.stack(inputs.blocks).double()
    if inputs.addend is not None:
        x[-1] += inputs.addend.double()
    inv_rms = (x.square().mean(-1) + ATTN_RES_EPS).rsqrt()
    out = []
    for query, weight in zip(inputs.queries, inputs.norm_weight, strict=True):
        probs = torch.softmax((x @ query.double()) * inv_rms, dim=0)
        if case.normalize_values:
            probs = probs * inv_rms
        merged = (probs[..., None] * x).sum(0)
        rstd = (merged.square().mean(-1, keepdim=True) + NORM_EPS).rsqrt()
        out.append(merged * rstd * weight.double())
    return torch.stack(out)


def run_unfused(case, inputs):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm

    merged = attn_res(
        inputs.blocks,
        inputs.addend,
        inputs.queries,
        normalize_values=case.normalize_values,
    )
    return torch.stack(
        [
            rms_norm(x, weight, NORM_EPS, output_dtype=BF16)
            for x, weight in zip(merged, inputs.norm_weight, strict=True)
        ]
    )


def run_fused(case, inputs):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res_rmsnorm

    return attn_res_rmsnorm(
        inputs.blocks,
        inputs.addend,
        inputs.queries,
        inputs.norm_weight,
        normalize_values=case.normalize_values,
        norm_eps=NORM_EPS,
        output_dtype=BF16,
    )


def bf16_ulp_distance(a, b):
    def ordered(x):
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    return (ordered(a) - ordered(b)).abs()


def reference_excess(out, ref):
    """Largest error as a fraction of the tolerance; above 1 is a failure."""
    error = (out.double() - ref).abs()
    return (error / (ref.abs() * REF_RTOL + REF_ATOL)).max().item()


def check(case, tokens, *, device, generator):
    """Return (max ULP, mismatch rate, reference excess, failure reasons)."""
    inputs = make_inputs(case, tokens, device=device, generator=generator)
    unfused, fused = run_unfused(case, inputs), run_fused(case, inputs)
    expected_shape = (case.queries, tokens, case.width)
    if fused.shape != expected_shape or fused.dtype != BF16:
        return 0, 0.0, 0.0, [f"got {tuple(fused.shape)} {fused.dtype}"]
    if not (fused.isfinite().all() and unfused.isfinite().all()):
        return 0, 0.0, 0.0, ["non-finite output"]

    ulp = bf16_ulp_distance(fused, unfused)
    max_ulp, mismatch = ulp.max().item(), (ulp > 0).double().mean().item()
    ref = reference(case, inputs)
    excess, unfused_excess = (reference_excess(x, ref) for x in (fused, unfused))

    reasons = []
    if max_ulp > MAX_ULP:
        query, row, col = (ulp == ulp.max()).nonzero()[0].tolist()
        reasons.append(
            f"{max_ulp} ULP from unfused at query {query}, row {row}, col {col}: "
            f"fused {fused[query, row, col].item():.6g}, "
            f"unfused {unfused[query, row, col].item():.6g}, "
            f"reference {ref[query, row, col].item():.6g}"
        )
    if mismatch > MAX_MISMATCH_RATE:
        reasons.append(f"{mismatch:.3%} of elements differ from unfused")
    if excess > 1:
        reasons.append(f"fused is {excess:.2f}x the reference tolerance")
    if unfused_excess > 1:
        reasons.append(f"unfused is {unfused_excess:.2f}x the reference tolerance")
    return max_ulp, mismatch, excess, reasons


def run(cases, *, device, seed):
    """Check every case at every token count; return the number of failures."""
    generator = torch.Generator(device=device).manual_seed(seed)
    failures = 0
    for i, case in enumerate(cases, start=1):
        results = [
            (tokens, *check(case, tokens, device=device, generator=generator))
            for tokens in TOKENS
        ]
        _, ulps, mismatches, excesses, reasons = zip(*results)
        failed = any(reasons)
        print(
            f"[{i}/{len(cases)}] {'FAIL' if failed else 'ok  '} {case}: "
            f"max {max(ulps)} ULP, {max(mismatches):.4%} differ, "
            f"{max(excesses):.2f}x reference tolerance",
            flush=True,
        )
        for tokens, *_, case_reasons in results:
            for reason in case_reasons:
                print(f"    T={tokens}: {reason}")
        failures += failed
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="width 4608 only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.cuda is None:
        sys.exit("This check needs an NVIDIA GPU.")
    major, minor = torch.cuda.get_device_capability()
    print(f"{torch.cuda.get_device_name()} (SM{major}{minor}), seed {args.seed}")
    if (major, minor) == (12, 0):
        print("WARNING: the model does not use this kernel on SM120.")

    cases = build_cases(args.quick)
    with torch.inference_mode():
        failures = run(cases, device="cuda", seed=args.seed)
    if failures:
        sys.exit(f"{failures} of {len(cases)} configurations failed")
    print(f"All {len(cases)} configurations passed")


if __name__ == "__main__":
    main()
