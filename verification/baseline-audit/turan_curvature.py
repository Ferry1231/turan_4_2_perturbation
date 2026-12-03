"""Split the Turan construction's four-root correction into curvature and auxiliary shift."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json


EDGES = {(0, 0, 1), (1, 1, 2), (0, 2, 2), (0, 1, 2)}
COLORS = range(3)


def edge(triple):
    return tuple(sorted(triple)) in EDGES


def flag(colors):
    return sum(1 << i for i, triple in enumerate(combinations(colors, 3)) if edge(triple))


def even_polynomial():
    # Compute every coefficient of the symmetrized density deficit before normalizing the weights.
    p = F(sum(edge(t) for t in product(COLORS, repeat=3)), 27)
    result = Counter()
    for t in product(COLORS, repeat=3):
        for degree in (0, 1, 2):
            for subset in combinations(t, degree):
                result[tuple(sorted(subset))] += (p-int(edge(t)))/27
    expected = Counter()
    for i, j in combinations(COLORS, 2):
        expected[i,i] += F(1,27)
        expected[j,j] += F(1,27)
        expected[i,j] -= F(2,27)
    if p != F(5,9) or result != expected:
        raise ArithmeticError("The linear term or symmetrized quadratic differs from the construction")
    return p


def check(certificate, blowups):
    p = even_polynomial()
    data = certificate.read_bytes()
    cert = json.loads(data)
    reference = json.loads(blowups.read_bytes())
    digest = sha256(data).hexdigest()
    auxiliary = F(*cert["aux"])
    if digest != reference["certificate_sha256"] or auxiliary != F(9,16):
        raise ValueError("Mismatched certificate or auxiliary")
    test = reference["tests"]["turan"]
    kernel = [[p-F(sum(edge((i,j,k)) for k in COLORS),3) for j in COLORS] for i in COLORS]
    eigenvalues = []
    for vector in ((1,1,1), (1,-1,0), (1,1,-2)):
        image = [sum(x*y for x,y in zip(row,vector)) for row in kernel]
        value = image[0]
        if image != [value*x for x in vector]:
            raise ArithmeticError("The conditional kernel does not preserve the expected eigenspaces")
        eigenvalues.append(str(value))
    if eigenvalues != ["0", "1/3", "1/3"] or any(
        kernel[i][j]+auxiliary-p != F(test["conditional_kernel"][i][j]) for i in COLORS for j in COLORS
    ):
        raise ArithmeticError("Conditional kernel or auxiliary shift differs from the construction")
    root_blocks = {b["root"]: F(b["value"]) for b in test["blocks"] if b["second"]}
    intrinsic = shift = F()
    blocks = []
    for block in cert["blocks"]:
        if not block["second"]:
            continue
        if (block["s"],block["l"]) != (4,5):
            raise ValueError("Unexpected second-order block")
        position = {h:i for i,h in enumerate(block["flags"])}
        profiles = Counter(tuple(position[flag(root+(c,))] for c in COLORS)
                           for root in product(COLORS, repeat=4) if flag(root) == block["root"])
        curvature = constant = F()
        for weight, vector in block["terms"]:
            if type(weight) is not int or weight <= 0:
                raise ArithmeticError("Nonpositive square weight")
            norm = max(map(abs, vector))
            scale = F(weight, 81*cert["den"]*norm**2)
            for (i,j,k), count in profiles.items():
                a,b,c = vector[i],vector[j],vector[k]
                curvature += scale * F(count * ((a-b)**2+(a-c)**2+(b-c)**2),81)
                constant += scale * (auxiliary-p) * F(count * (a+b+c)**2,9)
        if curvature+constant != root_blocks.pop(block["root"]):
            raise ArithmeticError("Curvature and shift disagree with an exhaustive seven-color pairing")
        blocks.append(dict(root=block["root"], intrinsic=str(curvature), auxiliary_shift=str(constant)))
        intrinsic += curvature
        shift += constant
    if root_blocks or intrinsic+shift != F(test["perturbation"]):
        raise ArithmeticError("The total differs from the verified construction")
    return dict(certificate_sha256=digest, density=str(p), auxiliary=str(auxiliary),
                intrinsic_kernel_diagonal=str(kernel[0][0]), intrinsic_kernel_off_diagonal=str(kernel[0][1]),
                intrinsic_kernel_eigenvalues=eigenvalues,
                symmetrized_deficit_squared_differences_coefficient="1/27",
                intrinsic=str(intrinsic), auxiliary_shift=str(shift), full_contribution=str(intrinsic+shift),
                blocks=blocks)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("blowups", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.certificate,args.blowups),indent=2))
