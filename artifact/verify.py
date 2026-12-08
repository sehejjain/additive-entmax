"""Exact and numerical checks for fixed-additive entmax representations."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, fsum
import json
import platform
import sys


def project(scores):
    ordered = sorted(scores, reverse=True)
    for count in range(len(scores), 0, -1):
        threshold = (sum(ordered[:count])-1)/count
        if ordered[count-1] > threshold:
            return tuple(max(F(0), score-threshold) for score in scores)
    raise AssertionError("empty support")


def edge_sampler(scores):
    n = len(scores)
    results = [F(0)]*n
    segments = [tuple(range(n))] if n == 2 else list(combinations(range(n),2))
    for i,j in segments:
        intercept = list(scores)
        intercept[j] -= 1
        slope = [0]*n
        slope[i], slope[j] = -1, 1
        for target in range(n):
            low, high = F(0), F(1)
            for other in range(n):
                change = slope[target]-slope[other]
                gap = intercept[other]-intercept[target]
                if change > 0:
                    low = max(low, gap/change)
                elif change < 0:
                    high = min(high, gap/change)
                else:
                    assert target == other
            results[target] += max(F(0), high-low)/len(segments)
    assert sum(results) == 1
    return tuple(results)


def sign(bits):
    return (-1)**(len(bits)-sum(bits))


def sparsemax_controls():
    grid = [F(i,4) for i in range(-8,9)]
    sizes = {}
    for n in (2,3):
        cases = 0
        for gaps in product(grid, repeat=n-1):
            scores = (F(0),) + tuple(-x for x in gaps)
            exact = project(scores)
            assert exact == edge_sampler(scores)
            cases += 1
        sizes[str(n)] = cases

    endpoints = ((F(-1,2),F(0)), (F(-1,2),F(0)), (F(-1,2),F(1)))
    values = {}
    volume = F(0)
    for bits in product((0,1),repeat=3):
        gaps = [pair[b] for pair,b in zip(endpoints,bits)]
        probability = project((F(0),) + tuple(-x for x in gaps))[0]
        values["".join(map(str,bits))] = str(probability)
        volume += sign(bits)*probability
    assert volume == F(-1,8)
    return {"grid_counts":sizes,"corners":values,"volume":str(volume)}


def threshold(scores, exponent, unit, steps):
    upper = max(scores)
    lower = upper-unit
    midpoint = (lower+upper)/2
    for _ in range(steps):
        midpoint = (lower+upper)/2
        if sum((score-midpoint)**exponent for score in scores if score > midpoint) > unit:
            lower = midpoint
        else:
            upper = midpoint
    return midpoint


def anchored(gaps,r,unit,steps):
    t = threshold([unit-unit]+[-x for x in gaps],r,unit,steps)
    return (-t)**r if t < 0 else unit-unit


def cdf_grid():
    axis = [i/4 for i in range(-6,7)]
    rows = []
    settings = [(3,r) for r in (1.25,1.5,2.0,3.5,4.5)] + [(4,2.0)]
    for n,r in settings:
        d = n-1
        values = {
            cell: anchored([axis[j] for j in cell],r,1.0,56)
            for cell in product(range(len(axis)),repeat=d)
        }
        offsets = list(product((0,1),repeat=d))
        volumes = []
        for cell in product(range(len(axis)-1),repeat=d):
            volumes.append(fsum(sign(bits)*values[tuple(i+j for i,j in zip(cell,bits))]
                               for bits in offsets))
        mass = fsum(volumes)
        assert min(volumes) >= -1e-10
        assert abs(mass-1) < 1e-12
        rows.append({"n":n,"r":r,"cells":len(volumes),"mass":mass,"minimum":min(volumes)})
    return rows


def quartic_sign_check():
    rows = []
    for i,j,k in combinations(range(1,16),3):
        a,b,c,q = (F(v,16) for v in (i,j-i,k-j,16-k))
        witness = 2*q*(1-q) + (2-12*q)*(a*b+a*c+b*c) + (48*q-12)*a*b*c
        assert witness > 0
        rows.append(witness)
    assert len(rows) == 455
    return {"compositions":len(rows),"minimum":str(min(rows))}


def high_dimension_boxes():
    exponents = ("1","1.25","1.5","1.75","2","2.25","3","3.5","4","4.5")
    scales = (12,20,30,40)
    rows = []
    with localcontext() as context:
        context.prec = 100
        for r_string in exponents:
            r = D(r_string)
            m = int(r)+2
            integer = r == int(r)
            shift = D("-0.5") if integer else D(1)
            divisor = D(m + (r == 1))
            origin = D(m)**(-1/r)
            analytic = sum((-1)**(m-j)*comb(m,j)*max(D(0), shift+j)**r
                           for j in range(m+1)) / divisor**r
            assert analytic < 0
            differences = []
            for power in scales:
                eta = D(2)**(-power)
                lower = -origin + eta*shift/m
                upper = lower + eta
                volume = sum((-1)**(m-j)*comb(m,j)*
                             anchored([lower]*(m-j)+[upper]*j,r,D(1),210)
                             for j in range(m+1))
                differences.append(str(volume/eta**r))
            final = D(differences[-1])
            assert final < 0 and abs(final/analytic-1) <= D("0.12")
            rows.append({"r":r_string,"rivals":m,"limit":str(analytic),
                         "powers":scales,"normalized":differences})
    return rows


def softmax_rectangles():
    values = []
    for m in range(1,7):
        volume = sum((-1)**(m-k)*comb(m,k)/(1+2*(m-k)+F(k,2))
                     for k in range(m+1))
        assert volume > 0
        values.append(str(volume))
    return values


if __name__ == "__main__":
    assert sys.version_info[:3] == (3,11,16) and platform.machine() == "arm64"
    output = {
        "sparsemax": sparsemax_controls(),
        "positive_cdf_grids": cdf_grid(),
        "quartic_interior": quartic_sign_check(),
        "negative_boxes": high_dimension_boxes(),
        "softmax_rectangles": softmax_rectangles(),
    }
    print(json.dumps(output,indent=2,sort_keys=True))
