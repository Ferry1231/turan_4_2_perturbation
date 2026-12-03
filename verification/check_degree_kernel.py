"""Test the null directions forced by exact degree stationarity in the ordinary PSD blocks."""

import argparse
from hashlib import sha256
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

from check_block_rescaling import degree_coefficient
from check_full_spectrum import family_matrices, family_plan
from independent_verify import read_distribution, triples


def difference(flags, root_size, first, second):
    edges = triples(root_size+2)
    p = edges.index((first,root_size,root_size+1))
    q = edges.index((second,root_size,root_size+1))
    return [((f >> p) & 1) - ((f >> q) & 1) for f in flags]


def sector_minimum(matrix, den, basis):
    # The basis vectors have disjoint supports.  Their Euclidean Gram matrix
    # is diagonal even for the unnormalized orbit sums and differences.
    inner = [[sum(x*y*matrix[i][j] for i,x in a for j,y in b) for b in basis] for a in basis]
    norms = [sum(x*x for _,x in v) for v in basis]
    grid = 10**14

    def positive_at(shift):
        n = len(basis)
        a = [[value*grid for value in row] for row in inner]
        for i in range(n):
            a[i][i] -= shift*den*norms[i]
        previous = 1
        for k in range(n):
            pivot = a[k][k]
            if pivot <= 0:
                return False
            for i in range(k+1,n):
                for j in range(k+1,n):
                    value, rest = divmod(pivot*a[i][j]-a[i][k]*a[k][j], previous)
                    if rest:
                        raise ArithmeticError("Nonintegral Bareiss update")
                    a[i][j] = value
            previous = pivot
        return True

    lo, hi = -grid, grid
    while not positive_at(lo):
        lo *= 2
    while positive_at(hi):
        hi *= 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if positive_at(mid):
            lo = mid
        else:
            hi = mid
    return dict(dimension=len(basis), strict_lower=str(Fraction(lo,grid)), upper=str(Fraction(hi,grid)))


def spectrum(distribution, certificate=None, pairing_log=None):
    rows, weights, den, digest = read_distribution(distribution)
    if min(weights) < 0 or sum(weights) != 1:
        raise ValueError("Expected a nonnegative unit-mass distribution")
    masses = [(row[0], int(w*den)) for row,w in zip(rows,weights,strict=True)]
    (block,matrix,divisor), = family_matrices(2,4,masses,den,False)
    actions, = family_plan(2,4,False)[1]
    swap = actions[1]
    n = len(swap)
    if any(swap[swap[i]] != i or matrix[i][j]!=matrix[swap[i]][swap[j]]
           for i in range(n) for j in range(n)):
        raise ArithmeticError("Root interchange does not commute with the exact moment matrix")
    pairs = [(i,j) for i,j in enumerate(swap) if i<j]
    symmetric = [[(i,1)] for i in range(n) if swap[i]==i] + [[(i,1),(j,1)] for i,j in pairs]
    alternating = [[(i,1),(j,-1)] for i,j in pairs]
    if len(symmetric)!=8 or len(alternating)!=3 or n!=11:
        raise ArithmeticError("The orbit vectors do not span the expected sectors")
    result = dict(distribution_sha256=digest,symmetric=sector_minimum(matrix,divisor,symmetric),
                  alternating=sector_minimum(matrix,divisor,alternating))
    if certificate is None:
        return result
    raw = certificate.read_bytes()
    cert_sha = sha256(raw).hexdigest()
    cert = json.loads(raw)
    piece, = [b for b in cert["blocks"] if (b["s"],b["l"],b["root"],b["second"])==(2,4,0,False)]
    if piece["flags"] != block["flags"]:
        raise ValueError("Certificate and physical flag coordinates differ")
    def form(v,w):
        return sum(x * sum(z*t for z,t in zip(row,w,strict=True)) for x,row in zip(v,matrix,strict=True))
    degree = difference(block["flags"],2,0,1)
    norm = sum(x*x for x in degree)
    degree_square = form(degree,degree)
    totals = dict.fromkeys(("symmetric","alternating","degree_diagonal","degree_cross","degree_orthogonal"),Fraction())
    traces = dict.fromkeys(("symmetric","alternating"),Fraction())
    for weight,v in piece["terms"]:
        if type(weight) is not int or weight<=0 or not any(v):
            raise ValueError("Expected a positive weighted square")
        scale = Fraction(weight,cert["den"]*max(map(abs,v))**2)
        for sign, key in ((1,"symmetric"),(-1,"alternating")):
            projection = [x+sign*v[swap[i]] for i,x in enumerate(v)]
            totals[key] += scale*Fraction(form(projection,projection),4*divisor)
            traces[key] += scale*Fraction(sum(x*x for x in projection),4)
        component = Fraction(sum(a*b for a,b in zip(v,degree,strict=True)),norm)
        diag = component**2*degree_square
        cross = 2*component*(form(v,degree)-component*degree_square)
        totals["degree_diagonal"] += scale*diag/divisor
        totals["degree_cross"] += scale*cross/divisor
        totals["degree_orthogonal"] += scale*(form(v,v)-diag-cross)/divisor
    text = pairing_log.read_text()
    pair = json.loads(text[text.index("{"):])
    ref, = [b for b in pair["block_pairings"] if (b["s"],b["l"],b["root"],b["second"])==(2,4,0,False)]
    expected = Fraction(ref["value"])
    if (pair["distribution_sha256"]!=digest or pair["certificate_sha256"]!=cert_sha or
            totals["symmetric"]+totals["alternating"]!=expected or
            sum(totals[k] for k in ("degree_diagonal","degree_cross","degree_orthogonal"))!=expected):
        raise ArithmeticError("Independent sector and degree decompositions disagree with the all-block pairing")
    result.update(certificate_sha256=cert_sha, pairing=str(expected), traces={k:str(x) for k,x in traces.items()},
                  contributions={k:str(x) for k,x in totals.items()})
    return result


def audit(distribution):
    rows, weights, den, digest = read_distribution(distribution)
    if min(weights) < 0 or sum(weights) != 1:
        raise ValueError("Expected a nonnegative unit-mass distribution")
    masses = [(row[0], int(weight*den)) for row, weight in zip(rows, weights, strict=True)]
    degree = sum(degree_coefficient(h)*w for (h,_), w in zip(rows,weights,strict=True))
    records = []
    for size in (2,3):
        squares = {pair:Fraction(0) for pair in combinations(range(size),2)}
        for block, matrix, divisor in family_matrices(size,size+2,masses,den,False):
            for pair in squares:
                flags = block["flags"]
                v = difference(flags, size, *pair)
                mv = [sum(c*x for c,x in zip(row,v,strict=True)) for row in matrix]
                square = Fraction(sum(x*z for x,z in zip(v,mv,strict=True)),divisor)
                i = max(range(len(flags)), key=lambda k:abs(mv[k]))
                mixed = Fraction(mv[i],divisor)
                diag = Fraction(matrix[i][i],divisor)
                determinant = square*diag - mixed**2
                records.append(dict(root_size=size,root=block["root"],pair=list(pair),square=str(square),
                                    max_absolute_mixed_moment=str(abs(mixed)),flag=flags[i],mixed_moment=str(mixed),
                                    flag_diagonal=str(diag),restricted_determinant=str(determinant)))
                squares[pair] += square
        if any(s != -Fraction(2,3)*degree for s in squares.values()):
            raise ArithmeticError("Degree and ordinary flag-square identities disagree")
    if len(records)!=7:
        raise ArithmeticError("Missing labelled root type or degree direction")
    return dict(distribution_sha256=digest, support=len(weights), degree_moment=str(degree), blocks=records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("distribution",type=Path)
    ap.add_argument("--spectrum",action="store_true",help="Enclose the least eigenvalue in each two-root symmetry sector.")
    ap.add_argument("--certificate",type=Path)
    ap.add_argument("--pairing-log",type=Path)
    args = ap.parse_args()
    if (args.certificate is None)!=(args.pairing_log is None) or (args.certificate and not args.spectrum):
        ap.error("Provide certificate and pairing log together with --spectrum")
    result = spectrum(args.distribution,args.certificate,args.pairing_log) if args.spectrum else audit(args.distribution)
    print(json.dumps(result,indent=2))
