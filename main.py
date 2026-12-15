"""Fast batch factorer for integers below 2**62.

Strategy, cheapest test first:
  * strip factors of two by trailing-zero count;
  * one batch gcd against the primorial of the odd primes up to 97
    finds every small factor at once, then those primes are divided out;
  * a perfect-square check (C-speed isqrt) catches prime squares
    before any rho work;
  * deterministic Miller-Rabin with size-tiered base sets proves the
    remaining prime factors (the 7-base set is exact below 2**64);
  * composite leftovers are split by staged CRT-packed Pollard-Brent.
    One rho sequence runs modulo the product of a group of composites,
    so each Python loop step advances the search for every group member
    at once.  After each stage (one Brent block, doubling each time)
    the survivors are regrouped into fewer, harder groups: every
    survivor's rho state is the projection of a common sequence, so
    CRT recombines those residues into the merged group's state with
    no steps redone.  Total packed steps therefore track the sum of
    collision times divided by the group size, instead of every group
    paying for its own hardest member.  A member that collides modulo
    both of its prime factors in one batch is finished by a plain
    single-number Brent search with a different polynomial.
"""

from math import gcd, isqrt, prod
from os import listdir

# Tunable packed-Brent parameters (benchmarked, see README).
GROUP = 4         # max composites packed into one rho product
BITS_CAP = 10000  # max total bits of one packed product
BATCH = 128       # rho steps between gcd checks
STAGE0 = 256      # first stage runs Brent blocks up to this size

# Odd primes up to 97 and their product, for the batch-gcd strip.
PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
          61, 67, 71, 73, 79, 83, 89, 97)
PRIMORIAL = prod(PRIMES)
# A leftover below this with no stripped factor must itself be prime.
SMALL_LIMIT = (PRIMES[-1] + 2) ** 2

# Deterministic Miller-Rabin base sets by size tier.  The first two
# tiers are the classic Jaeschke bounds; the 7-base set is exact for
# every n below 2**64, which covers the whole input range.
_BASES_SMALL = (2, 7, 61)                    # n < 4_759_123_141
_BASES_MID = (2, 3, 5, 7, 11)                # n < 2_152_302_898_747
_BASES_BIG = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    """Deterministic primality for odd n with no factor <= 97."""
    if n < 4759123141:
        bases = _BASES_SMALL
    elif n < 2152302898747:
        bases = _BASES_MID
    else:
        bases = _BASES_BIG
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    nm1 = n - 1
    for a in bases:
        if a >= n:
            a %= n
            if a == 0:
                continue
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == nm1:
                break
        else:
            return False
    return True


def single_split(n, c=1):
    """One proper factor of composite n via Brent's rho search.

    Cycles the polynomial constant until a split succeeds, so a
    simultaneous collision modulo both prime factors (gcd == n even
    after backtracking) just retries with the next polynomial.
    """
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        batch = BATCH
        while g == 1:
            x = y
            left = r
            while left > 0 and g == 1:
                step = batch if left > batch else left
                ys = y
                todo = step
                while todo >= 4:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    todo -= 4
                for _ in range(todo):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                left -= step
                g = gcd(q, n)
            r <<= 1
        if g == n:
            # Backtrack the last batch one step at a time.
            g = 1
            yb = ys
            while g == 1:
                yb = (yb * yb + c) % n
                g = gcd(x - yb, n)
        if g < n:
            return g
        c += 1


def crt_combine(residues, moduli):
    """Value congruent to residues[i] modulo moduli[i] for every i.

    The residues come from one common rho sequence, so they agree
    modulo any shared factor of the moduli.  Returns 2 (a fresh rho
    start) if they somehow do not, which stays correct, just slower.
    """
    result = residues[0] % moduli[0]
    mod = moduli[0]
    for residue, modulus in zip(residues[1:], moduli[1:]):
        residue %= modulus
        g = gcd(mod, modulus)
        diff = residue - result
        if diff % g:
            return 2
        step_mod = modulus // g
        if step_mod > 1:
            k = (diff // g * pow(mod // g, -1, step_mod)) % step_mod
            result += mod * k
        mod = mod // g * modulus
    return result


def packed_stage(group, r_start, r_limit, splits):
    """Run one stage of packed Brent over a group of composites.

    group items are [value, factor_list, rho_residue].  Members split
    during the stage are appended to splits as (item, factor) with
    factor 0 marking the single-number fallback; survivors are
    returned with their rho residue updated to the stage end.  The
    stage ends on a Brent block boundary whose last batch was already
    gcd-checked, so the next stage may safely restart its batch
    product at 1.
    """
    vals = [item[0] for item in group]
    res = [None] * len(vals)
    alive = list(range(len(vals)))
    big_n = prod(vals)
    residues = [item[2] for item in group]
    if residues.count(residues[0]) == len(residues):
        y = residues[0]
    else:
        y = crt_combine(residues, vals)
    c = 1
    q = 1
    r = r_start
    batch = BATCH
    while alive and r <= r_limit:
        x = y
        left = r
        while left > 0 and alive:
            step = batch if left > batch else left
            ys = y
            todo = step
            while todo >= 4:
                y = (y * y + c) % big_n
                q = q * (x - y) % big_n
                y = (y * y + c) % big_n
                q = q * (x - y) % big_n
                y = (y * y + c) % big_n
                q = q * (x - y) % big_n
                y = (y * y + c) % big_n
                q = q * (x - y) % big_n
                todo -= 4
            for _ in range(todo):
                y = (y * y + c) % big_n
                q = q * (x - y) % big_n
            left -= step
            g = gcd(q, big_n)
            if g == 1:
                continue
            q = 1
            problematic = []
            still = []
            for i in alive:
                m = vals[i]
                gm = gcd(g, m)
                if 1 < gm < m:
                    res[i] = gm
                elif gm == m:
                    problematic.append(i)
                else:
                    still.append(i)
            for i in alive:
                if res[i] is not None:
                    big_n //= vals[i]
            alive = still + problematic
            if not alive:
                break
            x %= big_n
            y %= big_n
            if problematic:
                # Replay the batch step by step to isolate the
                # members whose whole value divided the batch gcd.
                yb = ys % big_n
                for _ in range(step):
                    if not problematic:
                        break
                    yb = (yb * yb + c) % big_n
                    gb = gcd(x - yb, big_n)
                    if gb == 1:
                        continue
                    waiting = []
                    for i in problematic:
                        m = vals[i]
                        gm = gcd(gb, m)
                        if 1 < gm < m:
                            res[i] = gm
                        elif gm == m:
                            res[i] = 0  # simultaneous collision
                        else:
                            waiting.append(i)
                    problematic = waiting
                    removed = [i for i in alive if res[i] is not None]
                    for i in removed:
                        big_n //= vals[i]
                    alive = [i for i in alive if res[i] is None]
                    if not alive:
                        break
                    x %= big_n
                    y %= big_n
                    yb %= big_n
                for i in problematic:
                    res[i] = 0
                if problematic:
                    for i in problematic:
                        big_n //= vals[i]
                    alive = [i for i in alive if res[i] is None]
                    if alive:
                        x %= big_n
                        y %= big_n
        r <<= 1
    survivors = []
    for i in alive:
        group[i][2] = y % vals[i]
        survivors.append(group[i])
    for i, factor in enumerate(res):
        if factor is not None:
            splits.append((group[i], factor))
    return survivors


def classify(v, fac, work):
    """Route a leftover v (no prime factor <= 97) to its fate.

    Prime factors land in fac; composite pieces go on the work list
    as (value, fac) pairs for the packed splitter.
    """
    if v == 1:
        return
    root = isqrt(v)
    if root * root == v:
        if is_prime(root):
            fac.append(root)
            fac.append(root)
        else:
            work.append((root, fac))
            work.append((root, fac))
        return
    if is_prime(v):
        fac.append(v)
    else:
        work.append((v, fac))


def solve(data):
    """Factor the batch described by data (bytes) -> output bytes."""
    nums = list(map(int, data.split()))
    count = nums[0]
    xs = nums[1:1 + count]
    cache = {}
    work = []
    for x in xs:
        if x in cache:
            continue
        fac = []
        cache[x] = fac
        v = x
        if v % 2 == 0:
            tz = (v & -v).bit_length() - 1
            fac.extend([2] * tz)
            v >>= tz
        if v == 1:
            continue
        g = gcd(v, PRIMORIAL)
        if g > 1:
            # g is the squarefree small-factor part of v; factoring g
            # (usually tiny) beats trial-dividing v by every prime.
            for p in PRIMES:
                if p * p > g:
                    break
                if g % p == 0:
                    while v % p == 0:
                        fac.append(p)
                        v //= p
                    g //= p
                    if g == 1:
                        break
            if g > 1:
                # What remains of g is prime.
                while v % g == 0:
                    fac.append(g)
                    v //= g
        if v == 1:
            continue
        if v < SMALL_LIMIT:
            fac.append(v)
        else:
            classify(v, fac, work)
    while work:
        # One round: every composite here starts the same rho sequence,
        # so survivors of each stage can be regrouped and merged by CRT.
        # Pieces split off during the round wait for the next round.
        pool = [[value, fac, 2] for value, fac in work]
        work = []
        next_block = 1
        limit = STAGE0
        while pool:
            if next_block > 1 << 22:
                # Safety net: hand anything left to the single search.
                for value, fac, _ in pool:
                    factor = single_split(value, 2)
                    classify(factor, fac, work)
                    classify(value // factor, fac, work)
                break
            # Largest composites pack together; as easy members peel
            # off, the survivors regroup into fewer, harder groups.
            pool.sort(key=lambda item: item[0], reverse=True)
            groups = []
            group = []
            bits = 0
            for item in pool:
                size = item[0].bit_length()
                if group and (len(group) >= GROUP or bits + size > BITS_CAP):
                    groups.append(group)
                    group = []
                    bits = 0
                group.append(item)
                bits += size
            if group:
                groups.append(group)
            survivors = []
            splits = []
            for group in groups:
                survivors.extend(packed_stage(group, next_block, limit, splits))
            for item, factor in splits:
                value, fac, _ = item
                if not factor:
                    factor = single_split(value, 2)
                classify(factor, fac, work)
                classify(value // factor, fac, work)
            pool = survivors
            next_block = limit * 2
            limit = next_block
    rendered = {}
    lines = []
    for x in xs:
        line = rendered.get(x)
        if line is None:
            line = " ".join(map(str, sorted(cache[x])))
            rendered[x] = line
        lines.append(line)
    return ("\n".join(lines) + "\n").encode()


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "wb") as handle:
        handle.write(solve(data))


if __name__ == "__main__":
    main()
