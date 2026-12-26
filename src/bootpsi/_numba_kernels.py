"""Shared scalar reference and nopython kernels. Counts use exact integer-valued doubles."""

import math

import numpy as np

try:
    from numba import njit
    from numba.extending import register_jitable as kernel
except ImportError:
    njit = None

    def kernel(f):
        return f


@kernel
def init_rng(seed, state):
    for i in range(4):
        seed = np.uint64(seed + np.uint64(0x9E3779B97F4A7C15))
        z = seed
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        state[i] = z ^ (z >> np.uint64(31))


@kernel
def draw(u, state):
    pos = int(state[4])
    state[4] += np.uint64(1)
    if len(u):
        if pos >= len(u):
            return 0.0
        return u[pos]
    x = state[1] * np.uint64(5)
    x = ((x << np.uint64(7)) | (x >> np.uint64(57))) * np.uint64(9)
    t = state[1] << np.uint64(17)
    state[2] ^= state[0]
    state[3] ^= state[1]
    state[1] ^= state[2]
    state[0] ^= state[3]
    state[2] ^= t
    state[3] = (state[3] << np.uint64(45)) | (state[3] >> np.uint64(19))
    return float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@kernel
def pool(values, weights, ends, size):
    blocks = 0
    for j in range(size):
        values[blocks] = values[j]
        weights[blocks] = weights[j]
        ends[blocks] = j
        blocks += 1
        while blocks > 1 and values[blocks - 2] > values[blocks - 1]:
            k = blocks - 2
            values[k] = (values[k] * weights[k] + values[k + 1] * weights[k + 1]) / (
                weights[k] + weights[k + 1]
            )
            weights[k] += weights[k + 1]
            ends[k] = j
            blocks -= 1
    j = size
    for k in range(blocks - 1, -1, -1):
        first = 0 if k == 0 else int(ends[k - 1]) + 1
        while j > first:
            j -= 1
            values[j] = values[k]


@kernel
def nonzero(v):
    return 1e-300 if abs(v) < 1e-300 else v


@kernel
def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    flip = x > (a + 1) / (a + b + 2)
    if flip:
        tmp = a
        a = b
        b = tmp
        x = 1.0 - x
    factor = (
        math.exp(
            math.lgamma(a + b)
            - math.lgamma(a)
            - math.lgamma(b)
            + a * math.log(x)
            + b * math.log1p(-x)
        )
        / a
    )
    c = 1.0
    d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 1001):
        t = a + 2 * m
        for half in range(2):
            coeff = (
                m * (b - m) * x / ((t - 1) * t)
                if half == 0
                else -(a + m) * (a + b + m) * x / (t * (t + 1))
            )
            d = 1.0 / nonzero(1.0 + coeff * d)
            c = nonzero(1.0 + coeff / c)
            change = c * d
            h *= change
        if abs(change - 1.0) < 4e-16:
            break
    return 1.0 - factor * h if flip else factor * h


@kernel
def quantile(p):
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    # Invert erfc on the smaller tail, avoiding cancellation.
    tail = min(p, 1.0 - p)
    lo = 0.0
    hi = 40.0
    for i in range(64):
        mid = (lo + hi) * 0.5
        if 0.5 * math.erfc(mid / math.sqrt(2.0)) > tail:
            lo = mid
        else:
            hi = mid
    return -mid if p < 0.5 else mid


@kernel
def utility(cfg, des, n, y, x, z, method):
    width = int(cfg[6])
    q = (100.0 * x + cfg[15] * (n - y - x) + cfg[16] * z) / 100.0
    if method == 1:
        return q / n
    if method == 0:
        return (cfg[17] + q) / (n + cfg[17] + cfg[18])
    if cfg[16] == 0:
        return des[(n * width + y) * width + x]
    return betainc(cfg[18] + n - q, cfg[17] + q, 1.0 - cfg[19])


@kernel
def next12(cur, n, y, x, z, adm, cfg, des, u, state):
    doses = int(cfg[1])
    any_ok = 0
    for j in range(doses):
        if adm[j]:
            any_ok = 1
    if not any_ok:
        return -1
    rate = y[cur] / n[cur] if n[cur] > 0 else 0.0
    if (
        n[cur] >= cfg[11]
        and rate < cfg[8]
        and cur + 1 < doses
        and n[cur + 1] == 0
        and adm[cur + 1]
        and (not cfg[14] or adm[cur])
    ):
        return cur + 1
    if rate >= cfg[8]:
        for j in range(cur - 1, -1, -1):
            if adm[j]:
                return j
        if cfg[13] and cur > 0:
            return -2
        if adm[cur]:
            return cur
    else:
        top = cur if rate > cfg[7] and n[cur] >= cfg[10] else cur + 1
        best = -1.0
        count = 0
        first = 0
        second = 0
        last = 0
        for j in range(cur - 1, top + 1):
            if j < 0 or j >= doses or not adm[j]:
                continue
            score = utility(cfg, des, int(n[j]), int(y[j]), int(x[j]), int(z[j]), 2)
            if score > best:
                best = score
                count = 0
                first = j
            if score == best:
                count += 1
                if count == 2:
                    second = j
                last = j
        if count:
            if count > 1 and cfg[12]:
                pick = int(draw(u, state) * count)
                if pick == 0:
                    return first
                if pick == 1:
                    return second
            return last
    if cfg[13]:
        return -2
    for k in range(1, doses):
        if cur >= k and adm[cur - k]:
            return cur - k
        if cur + k < doses and adm[cur + k]:
            return cur + k
    return -1


@kernel
def admissible(n, y, x, adm, cfg, safe, active):
    width = int(cfg[6])
    ok = 1
    for j in range(int(cfg[1])):
        idx = int(n[j]) * width
        if not safe[idx + int(y[j])]:
            ok = 0
        adm[j] = ok if active[idx + int(x[j])] else 0


@kernel
def select(n, y, x, z, adm, cfg, des, values, weights, ends):
    doses = int(cfg[1])
    joint = cfg[0] == 2
    a = cfg[21]
    b = cfg[22]
    size = 0
    for j in range(doses):
        if n[j] > 0 and (joint or adm[j]):
            total = n[j] + a + b
            values[size] = (y[j] + a) / total
            weights[size] = (
                1.0
                if joint
                else 1.0
                / ((y[j] + a) * (n[j] - y[j] + b) / (total * total * (total + 1)))
            )
            size += 1
    pool(values, weights, ends, size)
    k = 0
    mtd = -1
    gap = 2.0
    for j in range(doses):
        if n[j] > 0 and (joint or adm[j]):
            v = values[k] if joint else values[k] + (k + 1) * 1e-10
            dist = abs(v - cfg[9])
            if (joint and dist <= gap + 1e-10) or (
                not joint and dist < gap and v <= cfg[23]
            ):
                gap = min(gap, dist)
                mtd = j
            k += 1
    if not joint:
        return mtd + 1
    best = -1.0
    obd = -1
    for j in range(mtd + 1):
        if adm[j] and n[j] > 0:
            value = utility(
                cfg, des, int(n[j]), int(y[j]), int(x[j]), int(z[j]), int(cfg[20])
            )
            if value > best + 1e-12:
                best = value
                obd = j
    return obd + 1


@kernel
def run(cfg, prob, fixed, safe, active, de, es, des, u, state, out, work, groups):
    kind = int(cfg[0])
    doses = int(cfg[1])
    cohorts = int(cfg[3])
    width = int(cfg[6])
    step = int(cfg[28])
    stride = 4 * doses + 4 + cohorts
    adm = work[0:doses]
    values = work[doses : 2 * doses]
    weights = work[2 * doses : 3 * doses]
    ends = work[3 * doses : 4 * doses]
    init_rng(state[5], state)
    for trial in range(int(cfg[2])):
        offset_curve = groups[trial] * doses * (3 if kind == 2 else 1)
        base = trial * stride
        n = out[base : base + doses]
        y = out[base + doses : base + 2 * doses]
        x = out[base + 2 * doses : base + 3 * doses]
        z = out[base + 3 * doses : base + 4 * doses]
        meta = base + 4 * doses
        cur = int(cfg[5])
        reason = 2
        limit = doses
        rounds = doses if cfg[27] else cohorts
        used = 0
        for i in range(rounds):
            size = int(cfg[4])
            if cfg[27]:
                cur = i
                size = int(fixed[i])
            else:
                out[meta + 4 + i] = cur + 1
                used += 1
            for patient in range(size):
                r = draw(u, state)
                tox = r < prob[offset_curve + cur]
                n[cur] += 1
                if tox:
                    y[cur] += 1
                if kind == 2:
                    v = draw(u, state)
                    rho = cfg[26]
                    if rho != 0.0:
                        normal = rho * quantile(r) + math.sqrt(
                            1.0 - rho * rho
                        ) * quantile(v)
                        v = 0.5 * math.erfc(-normal / math.sqrt(2.0))
                    if v < prob[offset_curve + cur + (2 if tox else 1) * doses]:
                        x[cur] += 1
                        if tox:
                            z[cur] += 1
            if cfg[27]:
                continue
            m = int(n[cur])
            t = int(y[cur])
            idx = m * width + t
            if kind == 2:
                admissible(n, y, x, adm, cfg, safe, active)
                nxt = next12(cur, n, y, x, z, adm, cfg, des, u, state)
                if nxt < 0:
                    reason = 0 if nxt == -1 else 3
                    break
                if cfg[24] > 0 and m >= cfg[24] and (cfg[25] or nxt == cur):
                    reason = 1
                    break
                cur = nxt
            else:
                if kind == 0 and i == cohorts - 1:
                    break
                if safe[idx] >= 1 or (
                    cur == 0
                    and active[idx] >= 1
                    and (kind == 1 or safe[m * width + m] >= 1)
                ):
                    limit = min(limit, cur)
                    if cur == 0:
                        reason = 0
                        break
                nxt = cur
                if kind == 0:
                    if t <= es[m] and cur + 1 < limit:
                        nxt = cur + 1
                    elif t >= de[m] and cur > 0:
                        nxt = cur - 1
                    if m >= cfg[24] and nxt == cur:
                        reason = 1
                        break
                elif cur >= limit:
                    nxt = cur - 1
                else:
                    offset = (m // step) * ((m // step - 1) * step + 2) // 2 + t
                    down = 0
                    up = 0
                    if cur > 0:
                        h = int(n[cur - 1]) // step
                        left = h * ((h - 1) * step + 2) // 2 + int(y[cur - 1])
                        if de[left * int(cfg[29]) + offset]:
                            down = 1
                    if cur + 1 < limit:
                        h = int(n[cur + 1]) // step
                        right = h * ((h - 1) * step + 2) // 2 + int(y[cur + 1])
                        if es[offset * int(cfg[29]) + right]:
                            up = 1
                    nxt = cur + up - down
                cur = nxt
        if kind == 2:
            admissible(n, y, x, adm, cfg, safe, active)
        else:
            ok = 1
            for j in range(doses):
                idx = int(n[j]) * width + int(y[j])
                if safe[idx] > 1 or (j == 0 and active[idx] > 1):
                    ok = 0
                adm[j] = ok
        if reason == 2 or reason == 1:
            out[meta] = select(n, y, x, z, adm, cfg, des, values, weights, ends)
        out[meta + 1] = used
        out[meta + 2] = reason
        out[meta + 3] = float(state[4])
    return 0


def standalone_next12(cur, n, y, x, z, adm, cfg, des, u, state):
    init_rng(state[5], state)
    return next12(cur, n, y, x, z, adm, cfg, des, u, state)


compiled_next12 = njit(cache=True)(standalone_next12) if njit else None
compiled = njit(cache=True)(run) if njit else None
compiled_pool = njit(cache=True)(pool) if njit else None
