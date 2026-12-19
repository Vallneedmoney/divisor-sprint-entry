"""Divisor Sum Sprint: exact sigma(X) for 2 <= X < 2^62, fast in pure Python.

Strategy, tuned by local benchmarks on hard semiprimes near 2^31, primes
near 2^62, smooth numbers and squares:

* Strip factors of two with the low-bit trick.
* One gcd against the primorial of the odd primes up to 1000 finds every
  small prime factor at once (a single C gcd instead of 167 Python mods);
  the gcd itself is then factored by trial division bounded by its root.
* A leftover below 1009^2 with no factor up to 1000 is prime outright.
* Perfect squares are caught with the integer square root, so p^2 with
  p near 2^31 never reaches rho; the root is factored once with doubled
  multiplicity, which also handles (pq)^2.
* Primality is deterministic Miller-Rabin: small prime bases under the
  published strong-pseudoprime thresholds, and the seven-base set that is
  exact below 2^64 above them.  Base 2 runs first and rejects almost
  every composite in one built-in pow.
* Composites that survive get a cube check and, when large, a short
  Fermat scan (close-prime products fall out in a few steps), then
  Pollard-Brent with batched gcd: differences are multiplied in chunks
  of eight before reducing mod n, and both inner loops are unrolled.
  The polynomial constant depends on n, so the published x^2+1 restart
  traps do not apply; a failed run still restarts with the next constant.
* Sigma is assembled from prime exponents, duplicates are cached, and
  the input file is read once and the output written once.
"""

import os
from math import gcd, isqrt

# Odd primes up to 1000.
SMALL = (
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
    71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
    149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293,
    307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383,
    389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463,
    467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569,
    571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647,
    653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743,
    751, 757, 761, 769, 773, 787, 791, 797, 809, 811, 821, 823, 827, 829,
    839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937,
    941, 947, 953, 967, 971, 977, 983, 991, 997,
)

PRIMORIAL = 1
for _p in SMALL:
    PRIMORIAL *= _p
del _p


def is_prime(n):
    """Deterministic Miller-Rabin, exact for every n below 2^64."""
    for p in (2, 3, 5, 7, 11, 13):
        if n % p == 0:
            return n == p
    # Fewer bases below the smallest strong pseudoprime to each set;
    # the seven-base set above the last threshold is exact below 2^64.
    if n < 25326001:
        bases = (2, 3, 5)
    elif n < 3215031751:
        bases = (2, 3, 5, 7)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    elif n < 3474749660383:
        bases = (2, 3, 5, 7, 11, 13)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    t = n - 1
    s = (t & -t).bit_length() - 1
    d = t >> s
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == t:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == t:
                break
        else:
            return False
    return True


def brent(n):
    """One proper factor of an odd composite n, by Pollard-Brent."""
    c = 3 + (n % 64)
    y = 2
    while True:
        g = 1
        r = 1
        q = 1
        x = y
        ys = y
        while g == 1:
            x = y
            if r >= 4:
                for _ in range(r // 4):
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
            else:
                for _ in range(r):
                    y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                for _ in range(lim // 8):
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    q %= n
                for _ in range(lim % 8):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            # The batch swallowed both factors: replay it step by step.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
            if g == n:
                # This polynomial closed without a factor; try the next.
                c += 1
                y = 2
                continue
        return g


def sigma(x):
    """Sum of all positive divisors of x, exact."""
    result = 1
    e = (x & -x).bit_length() - 1
    if e:
        result = (1 << (e + 1)) - 1
        x >>= e
        if x == 1:
            return result
    g = gcd(x, PRIMORIAL)
    if g > 1:
        gg = g
        for p in SMALL:
            if p * p > gg:
                break
            if gg % p == 0:
                gg //= p
                cnt = 0
                while x % p == 0:
                    x //= p
                    cnt += 1
                result *= (p ** (cnt + 1) - 1) // (p - 1)
                if gg == 1:
                    break
        if gg > 1:
            # What is left of the gcd is a single prime up to 1000.
            p = gg
            cnt = 0
            while x % p == 0:
                x //= p
                cnt += 1
            result *= (p ** (cnt + 1) - 1) // (p - 1)
        if x == 1:
            return result
    # Leftover x has no prime factor up to 1000; neither does any part
    # split off it below, which the small-leftover shortcut relies on.
    stack = [(x, 1)]
    fac = []
    while stack:
        m, mult = stack.pop()
        if m < 1018081:  # 1009^2: no factor up to 1000 means prime
            fac.append((m, mult))
            continue
        s = isqrt(m)
        if s * s == m:
            stack.append((s, mult * 2))
            continue
        if is_prime(m):
            fac.append((m, mult))
            continue
        r = round(m ** (1 / 3))
        if r > 1 and r * r * r == m:
            stack.append((r, mult * 3))
            continue
        d = 0
        if m >= 1 << 40:
            # Short Fermat scan: close-prime products split at once.
            a = s + 1
            b2 = a * a - m
            for _ in range(24):
                b = isqrt(b2)
                if b * b == b2:
                    d = a - b
                    break
                b2 += a + a + 1
                a += 1
        if d <= 1:
            d = brent(m)
        stack.append((d, mult))
        stack.append((m // d, mult))
    fac.sort()
    i = 0
    while i < len(fac):
        p, e = fac[i]
        i += 1
        while i < len(fac) and fac[i][0] == p:
            e += fac[i][1]
            i += 1
        result *= (p ** (e + 1) - 1) // (p - 1)
    return result


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read().split()
    count = int(data[0])
    cache = {}
    out = []
    for token in data[1:1 + count]:
        v = int(token)
        r = cache.get(v)
        if r is None:
            r = sigma(v)
            cache[v] = r
        out.append(str(r))
    stem = name[:-3] if name.endswith(".in") else name.rsplit(".", 1)[0]
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


main()
