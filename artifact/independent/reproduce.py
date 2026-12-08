"""Independent finite-box and singular-law checks. Emits deterministic JSON to stdout."""
import itertools
import json
import math
import resource
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q


def affine_projection(scores):
    """Exact candidate thresholds from every nonempty support."""
    for size in range(1, len(scores) + 1):
        for support in itertools.combinations(scores, size):
            t = (sum(support) - 1) / size
            p = tuple(max(Q(0), x - t) for x in scores)
            if sum(p) == 1:
                return p
    raise AssertionError("inconsistent support")


def edge_mass(scores):
    """For each candidate, intersect its pairwise linear winning constraints."""
    n = len(scores)
    mass = [Q(0) for _ in scores]
    for a, b in itertools.combinations(range(n), 2):
        slope = [int(i == b) - int(i == a) for i in range(n)]
        offset = [x - int(i == b) for i, x in enumerate(scores)]
        for i in range(n):
            lo, hi = Q(0), Q(1)
            for j in range(n):
                if i == j:
                    continue
                h = (offset[j] - offset[i]) / (slope[i] - slope[j])
                if slope[i] > slope[j]:
                    lo = max(lo, h)
                else:
                    hi = min(hi, h)
            mass[i] += max(Q(0), hi - lo) / math.comb(n, 2)
    return tuple(mass)


def sparse_checks():
    checked = {}
    for n in (2, 3):
        grid = [Q(i, 4) for i in range(-8, 9)]
        for tail in itertools.product(grid, repeat=n - 1):
            scores = (Q(0),) + tail
            assert edge_mass(scores) == affine_projection(scores)
        checked[str(n)] = n * len(grid) ** (n - 1)
    corners = []
    for b in itertools.product(range(2), repeat=3):
        gaps = [Q(-1, 2) + v * h for v, h in zip(b, (Q(1, 2), Q(1, 2), Q(3, 2)))]
        value = affine_projection([Q(0)] + [-x for x in gaps])[0]
        corners.append((b, value))
    contrast = sum((-1) ** (3 - sum(b)) * v for b, v in corners)
    assert contrast == Q(-1, 8)
    return {"probabilities": checked, "corners": [str(v) for _, v in corners],
            "contrast": str(contrast)}


def power_quarters(x, quarters):
    """x^(quarters/4) without logarithms; all frozen powers are quarters."""
    assert x > 0
    whole, remainder = divmod(quarters, 4)
    value = x ** whole
    if remainder:
        half = x.sqrt()
        if remainder & 2:
            value *= half
        if remainder & 1:
            value *= half.sqrt()
    return value


def anchored(scores, q):
    if q == 8:
        # Solve the quadratic explicitly on each candidate active prefix.
        ordered = sorted(scores, reverse=True)
        for k in range(1, len(scores) + 1):
            active = ordered[:k]
            mean = sum(active) / k
            budget = 1 - sum((x - mean) ** 2 for x in active)
            if budget < 0:
                continue
            t = mean - (budget / k).sqrt()
            if t <= active[-1] and (k == len(scores) or t >= ordered[k]):
                return max(D(0), scores[0] - t) ** 2
        raise AssertionError("missing quadratic threshold")
    lower, upper = max(scores) - 1, max(scores)
    t = lower
    for _ in range(180):
        active = [x - t for x in scores if x > t]
        values = [power_quarters(x, q) for x in active]
        error = sum(values) - 1
        if abs(error) <= D("1e-88"):
            return power_quarters(scores[0] - t, q) if scores[0] > t else D(0)
        if error > 0:
            lower = t
        else:
            upper = t
        derivative = D(q) / 4 * sum(v / x for x, v in zip(active, values))
        proposal = t + error / derivative
        t = proposal if lower < proposal < upper else (lower + upper) / 2
    raise AssertionError("threshold residual")


def volume_grid(n, q):
    d = n - 1
    points = range(13)
    corners = {}
    for pos in itertools.product(points, repeat=d):
        scores = [D(0)] + [D(6 - j) / 4 for j in pos]
        corners[pos] = anchored(scores, q)
    # Successive one-axis differencing is independent of subset inclusion/exclusion code.
    for axis in range(d):
        reduced = {}
        for key, value in corners.items():
            prev = key[:axis] + (key[axis] - 1,) + key[axis + 1:]
            if prev in corners:
                reduced[key] = value - corners[prev]
        corners = reduced
    minimum, total = min(corners.values()), sum(corners.values())
    assert minimum >= D("-1e-10") and abs(total - 1) < D("1e-82")
    return {"boxes": len(corners), "minimum": f"{minimum:.8E}", "total": f"{total:.14f}"}


def interior_certificate():
    values = []
    for cuts in itertools.combinations(range(1, 16), 3):
        bounds = (0,) + cuts + (16,)
        a = [Q(v - u, 16) for u, v in zip(bounds, bounds[1:])]
        def elementary(k):
            return sum(math.prod(group) for group in itertools.combinations(a, k))
        p = elementary(2) - 6 * elementary(3) + 24 * elementary(4)
        expanded = sum(x ** 3 * y for x, y in itertools.permutations(a, 2))
        expanded += 2 * sum((x * y) ** 2 for x, y in itertools.combinations(a, 2))
        expanded -= sum(x ** 2 * y * z for x, y, z in itertools.permutations(a, 3)) / 2
        expanded += 12 * math.prod(a)
        assert p == expanded and p > 0
        values.append(p)
    return {"compositions": len(values), "minimum_P": str(min(values)), "maximum_P": str(max(values))}


def boundary_box(q):
    r = D(q) / 4
    m = q // 4 + 2
    offset = D(-1) / 2 if q % 4 == 0 else D(1)
    base = D(m) ** (-1 / r)
    def difference(sequence):
        while len(sequence) > 1:
            sequence = [v - u for u, v in zip(sequence, sequence[1:])]
        return sequence[0]
    divisor = m + int(q == 4)
    limit = difference([power_quarters((offset + k) / divisor, q) if offset + k > 0 else D(0)
                        for k in range(m + 1)])
    assert limit < 0
    rows = []
    for bits in (12, 20, 30, 40):
        eta = D(2) ** -bits
        low_score = base - eta * offset / m
        grouped = [anchored([D(0)] + [low_score] * (m - k) + [low_score - eta] * k, q)
                   for k in range(m + 1)]
        normalized = difference(grouped) / power_quarters(eta, q)
        relative = abs(normalized / limit - 1)
        rows.append({"bits": bits, "scaled": f"{normalized:.15E}", "relative_error": f"{relative:.6E}"})
    assert normalized < 0 and relative < D("0.12")
    return {"r": str(Q(q, 4)), "rivals": m, "limit": f"{limit:.15E}", "scales": rows}


def softmax_checks():
    results = {}
    for d in range(1, 8):
        probs = [Q(1) / (1 + 2 * (d - k) + Q(k, 2)) for k in range(d + 1)]
        for _ in range(d):
            probs = [v - u for u, v in zip(probs, probs[1:])]
        assert probs[0] > 0
        results[str(d)] = str(probs[0])
    return results


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    getcontext().prec = 106
    results = {
        "sparsemax": sparse_checks(),
        "positive_grids": {f"N={n},r={Q(q, 4)}": volume_grid(n, q)
                           for n, q in [(3, 5), (3, 6), (3, 8), (3, 14), (3, 18), (4, 8)]},
        "interior": interior_certificate(),
        "boundary": [boundary_box(q) for q in (4, 5, 6, 7, 8, 9, 12, 14, 16, 18)],
        "softmax_by_rivals": softmax_checks(),
    }
    print(json.dumps(results, indent=2, sort_keys=True))
