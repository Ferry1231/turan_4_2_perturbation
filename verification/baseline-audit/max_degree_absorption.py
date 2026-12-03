"""Compute the exact degree multiplier removable by a rank-one update of the two-root Gram."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import gcd, lcm
from pathlib import Path

from station_square import degree_difference, project


def determinant(a):
    if not a:
        return 1
    return sum((-1)**j*x*determinant([row[:j]+row[j+1:] for row in a[1:]])
               for j,x in enumerate(a[0]))


def audit(path):
    raw = path.read_bytes()
    cert = json.loads(raw)
    block, = [b for b in cert["blocks"] if (b["s"],b["l"],b["root"],b["second"])==(2,4,0,False)]
    flags = block["flags"]
    swap = [flags.index(min(project(f,4,(1,0,2,3)),project(f,4,(1,0,3,2)))) for f in flags]
    pairs = [(i,j) for i,j in enumerate(swap) if i<j]
    v = [degree_difference(f) for f in flags]
    if len(pairs)!=3 or any(swap[swap[i]]!=i or v[i]!=-v[swap[i]] for i in range(len(flags))):
        raise ArithmeticError("Failed to identify the alternating degree direction")
    # The orbit differences span the alternating sector. Restricting the Gram
    # before or after averaging root orientations gives exactly the same matrix.
    d = [v[i]-v[j] for i,j in pairs]
    a = [[F(0) for _ in pairs] for _ in pairs]
    for weight, vec in block["terms"]:
        if type(weight) is not int or weight<=0 or len(vec)!=len(flags) or not any(vec):
            raise ValueError("Invalid weighted square")
        scale = F(weight, cert["den"]*max(map(abs,vec))**2)
        coordinates = [vec[i]-vec[j] for i,j in pairs]
        for i,x in enumerate(coordinates):
            for j,y in enumerate(coordinates):
                a[i][j] += scale*x*y
    constraints = []
    limits = []
    for size in range(1,4):
        for ids in combinations(range(3),size):
            minor = determinant([[a[i][j] for j in ids] for i in ids])
            after = determinant([[a[i][j]-d[i]*d[j] for j in ids] for i in ids])
            slope = minor-after
            if minor<0 or slope<0:
                raise ArithmeticError("Unexpected principal minor of a positive Gram")
            constraints.append(dict(indices=list(ids),intercept=str(minor),decrease_per_unit=str(slope)))
            if slope:
                limits.append(minor/slope)
    cap = min(limits)
    checks = [F(c["intercept"])-cap*F(c["decrease_per_unit"]) for c in constraints]
    if min(checks)<0 or not any(not x and F(c["decrease_per_unit"])>0 for x,c in zip(checks,constraints)):
        raise ArithmeticError("Boundary is not attained by a decreasing principal minor")
    ids = next(c["indices"] for c,x in zip(constraints,checks) if not x and F(c["decrease_per_unit"])>0)
    z = [F(0)]*3
    for ii,i in enumerate(ids):
        z[i] = sum((-1)**(ii+jj)*d[j]*determinant([[a[r][c] for c in ids if c!=i]
                             for r in ids if r!=j]) for jj,j in enumerate(ids))
    common = lcm(*(w.denominator for w in z))
    integers = [int(w*common) for w in z]
    divisor = gcd(*integers)
    witness = [0]*len(flags)
    for coord,(i,j) in zip(integers,pairs,strict=True):
        witness[i], witness[j] = coord//divisor, -coord//divisor
    # Independently evaluate the limiting quotient directly on the original
    # flag coordinates. Every larger subtraction is negative on this vector.
    quadratic = sum(F(weight,cert["den"]*max(map(abs,vec))**2)
                    *sum(x*y for x,y in zip(vec,witness,strict=True))**2 for weight,vec in block["terms"])
    degree_pair = sum(x*y for x,y in zip(v,witness,strict=True))
    if not degree_pair or quadratic/degree_pair**2!=cap:
        raise ArithmeticError("The raw flag squares do not attain the claimed cutoff")
    gamma = F(cert["stationarity"], cert["den"])
    if gamma<=0:
        raise ValueError("Expected a positive degree multiplier")
    removable = min(gamma, F(2,3)*cap)
    return dict(certificate_sha256=sha256(raw).hexdigest(), flag_pairs=[[flags[i],flags[j]] for i,j in pairs],
                alternating_degree_coordinates=d, original_multiplier=str(gamma),
                maximum_psd_subtraction=str(cap), removable_degree_multiplier=str(removable),
                remaining_degree_multiplier=str(gamma-removable), removable_fraction=str(removable/gamma),
                witness_by_flag=[[f,x] for f,x in zip(flags,witness,strict=True) if x],
                witness_quadratic=str(quadratic), witness_degree_pairing=degree_pair, principal_minors=constraints)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("certificate",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.certificate),indent=2))
