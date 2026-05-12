# Case B2: Across-family process-isomer pair (Annotator A, same problem as B1)

**Problem:** HMMT25 problem hmmt25-7 (deepseek_r1_0528_qwen3_8b)

On the same HMMT25 problem, runs 1 (family 0) and 11 (family 1) both reach
the correct answer via the binary-expansion connection, but their intermediate
computational routes diverge.

## Run 1 (family 0) --- numerical-first path

Run 1 begins by numerically computing individual terms and accumulating partial
sums before attempting to identify structure:

```
n=1: +1/2
n=2: -1/4
n=3: +1/8
n=4: -1/16
n=5: +1/32
n=6: +1/64
n=7: +1/128
n=8: -1/256

So the sum of first 8 terms:
1/2, -1/4, +1/8, -1/16, +1/32, +1/64, +1/128, -1/256.

Let me calculate numerically.
1/2 = 0.5
-1/4 = -0.25, sum so far 0.25
+1/8 = 0.125, sum 0.375
-1/16 = -0.0625, sum 0.3125
+1/32 = 0.03125, sum 0.34375
+1/64 = 0.015625, sum 0.359375
+1/128 = 0.0078125, sum 0.3671875
-1/256 = -0.00390625, sum = 0.36328125

Now, the remaining terms are positive and decreasing,
but I need the exact sum.
I am considering the sign of sin(2^n). Since sine is
periodic with period 2pi, the sign depends on the
fractional part of 2^n / (2pi) ...
```

## Run 11 (family 1) --- theory-first path

Run 11, by contrast, immediately sets up the fractional-part characterisation
and works algebraically from the start:

```
sin(2pi f) is positive when 0 < 2pi f < pi,
i.e., 0 < f < 1/2.
sin(2pi f) < 0 when 1/2 < f < 1.

So sgn(sin(2^n)) = 1 if {2^n / (2pi)} < 1/2,
                  -1 if {2^n / (2pi)} > 1/2,
where f = {x / (2pi)}.

But x = 2^n, so f_n = {2^n / (2pi)}.

Now the sum is
  sum_{n=1}^inf [1 if {2^n/(2pi)} < 1/2,
                 -1 otherwise] / 2^n.

Since {2^n / (2pi)} is the fractional part,
and 2^n / (2pi) = 2^{n-1} / pi.
Now, the key point is that the sequence
2^n / (2pi) mod 1, or equivalently,
the fractional parts {2^n / (2pi)} ...
```

**Diagnostic point:** Both runs ultimately converge on the binary-expansion
identity and reach the same numerical answer, yet their intermediate computation
differs: run 1 accumulates numerical evidence before theorising, while run 11
derives the algebraic framework first. SliceGraph places them in different families
because their activation-key trajectories traverse different non-trivial blocks
during this intermediate divergence, even though a coarse "same strategy?"
annotation would judge both as "binary-expansion approach."
