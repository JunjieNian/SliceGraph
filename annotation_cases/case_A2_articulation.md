# Case A2: Articulation transition versus matched non-articulation control (Annotator B)

**Problem:** HMMT25 problem hmmt25-0 (deepseek_r1_8b)

A true articulation crossing as a *strategy shift*:
the run stops trying to enumerate divisors directly and pivots to prime factorisation
as the organising representation.

## Before articulation

```
I need to find the sum of the positive divisors of 9! that end with a 1.
First, I should calculate 9!.

9! is 9 x 8 x 7 x 6 x 5 x 4 x 3 x 2 x 1. Let me compute that.

9 x 8 = 72
72 x 7 = 504
504 x 6 = 3024
3024 x 5 = 15120
15120 x 4 = 60480
60480 x 3 = 181440
181440 x 2 = 362880
362880 x 1 = 362880

So, 9! = 362880.

Now, I need to find all positive divisors of 362880
that end with the digit 1.
Divisors are numbers that divide evenly into 362880,
and I'm only interested in those whose last digit is 1.

Since ...
```

## After articulation

```
362880 is a large number,
listing all divisors might be tedious.
I should find a smarter way by considering
the prime factorisation of 9!.

9! = 362880, but let's factor it into primes.

9! = 1 x 2 x 3 x 4 x 5 x 6 x 7 x 8 x 9

Prime factors:

2: floor(9/2) + floor(9/4) + floor(9/8) = 4 + 2 + 1 = 7

Standard way: for prime p, exponent is sum_{k=1}^inf floor(n/p^k)

So for p=2, n=9:
floor(9/2) = 4
floor(9/4) = 2
floor(9/8) = 1
floor(9/16) = 0, so total 4+2+1=7

For p=3:
floor(9/3) = 3
floor(9/9) = 1
floor(9/27) = ...
```

## Matched non-articulation control

```
2 or 5, so d must be coprime to 10, i.e., gcd(d,10)=1.

But in our case, d is odd, so not divisible by 2,
and if not divisible by 5, then yes, gcd(d,10)=1.

But in our divisor, d is composed of primes 3,5,7,
but if it includes 5, then it's divisible by 5,
so last digit can't be 1.

Moreover, even if it doesn't include 5,
but includes 3 and 7,
it might still not end with 1.

But first, necessary condition:
d must not be divisible by 5,
so b=0 in the exponent.

Similarly, must be odd,
which we already have by setting exponent of 2 to 0.

So, d = 3^a x 7^c, with a from 0 to 4, c from 0 to 1.

But d must divide 9!, which it does as long as a<=4, c<=1.

Now, d must be congruent to 1 mod 10.

Since d is composed of primes 3 and 7, and we ...
```

**Diagnostic point:** The matched non-articulation control is labelled *continuation*,
so the articulation signal is not just adjacent-slice lexical
change but a genuine reframing of the solution procedure.
