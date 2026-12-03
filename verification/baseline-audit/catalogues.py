"""Compare the published LV generator, our solver catalogue and actual verifier rows."""

from argparse import ArgumentParser
from array import array
import ctypes
from hashlib import sha256
from itertools import combinations
import json
from math import factorial
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as iv


def emit_lv(source, work):
    s = source.read_text()
    if (
        sha256(source.read_bytes()).hexdigest()
        != "c73432d8e05f044d95c9e12e39c45e46711b85ddbd536f170e1edfc03035f6b2"
    ):
        raise ValueError("Different LV source revision")
    # Keep upstream enumeration, canonicalization, tetrahedron predicate and initialization.
    pre = s[: s.index("int is_K5_free(")]
    for line in ("#include<mpfr.h>", "#include<mpfi.h>"):
        pre = pre.replace(line, "")
    pre = (
        pre.replace("unsigned _BitInt(64)", "unsigned long long")
        .replace("__builtin_stdc_count_ones", "__builtin_popcountll")
        .replace("__builtin_stdc_trailing_zeros", "__builtin_ctzll")
    )
    pre = pre.replace(
        "codeg[pair_count(MAX_ORDER)]", "codeg[MAX_ORDER*(MAX_ORDER-1)/2]"
    )
    init = s[
        s.index("  flag_list[0].size = perm_list[0].size") : s.index(
            "  for (int i = 0, arg_id = 1;"
        )
    ]
    out = work / "lv-enumerate.c"
    out.write_text(
        pre
        + "\nint main(void) {\n"
        + init
        + """
      f_flag_data_feasibility = &is_K4_free;
      Tflag_list *L=get_flag_list(7,0,0);
      for(long i=0;i<L->size;i++){
        unsigned long long m=0;
        int bit=0;
        for(int a=0;a<7;a++)for(int b=a+1;b<7;b++)for(int c=b+1;c<7;c++,bit++)
          if(trG(&L->data[i],a,b,c)) m |= 1ULL<<bit;
        if(fwrite(&m,8,1,stdout)!=1)return 2;
      }
      return 0;
    }"""
    )
    subprocess.run(
        ["gcc", "-O3", "-fopenmp", str(out), "-o", str(work / "lv-enumerate")],
        check=True,
    )
    with (work / "lv.bin").open("wb") as dest:
        subprocess.run([str(work / "lv-enumerate")], stdout=dest, check=True)


def verifier_rows(item):
    rows = array("Q")

    def save(mask):
        rows.append(mask)
        return 0, None

    iv.score = save
    raw, n, *_ = iv.extend(item)
    assert n == len(rows)
    return raw, rows


def emit_verifier(work):
    iv.T7 = iv.triples(7)
    iv.CANON, legal = iv.six_classes()
    iv.CARDS = [
        iv.projection(
            [iv.T7.index(e) for e in combinations([x for x in range(7) if x != v], 3)]
        )
        for v in range(6)
    ]
    pos = [iv.T7.index(p + (6,)) for p in combinations(range(6), 2)]
    iv.LINK = [
        sum(1 << x for j, x in enumerate(pos) if k >> j & 1) for k in range(32768)
    ]
    raw = 0
    with (
        get_context("fork").Pool(12) as pool,
        (work / "verifier.bin").open("wb") as out,
    ):
        for count, rows in pool.imap_unordered(verifier_rows, legal):
            raw += count
            rows.tofile(out)
    assert raw == 13051375


def compare(work, lib):
    fn = ctypes.CDLL(str(lib)).check_classes
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int64
    expected = None
    report = {}
    for key in ["solver", "lv", "verifier"]:
        if key == "solver":
            with (HERE.parent / "working-hosts.txt").open() as f:
                data = array("Q", (int(line) for line in f))
        else:
            data = array("Q")
            data.frombytes((work / (key + ".bin")).read_bytes())
        canonical = array("Q", [0]) * len(data)
        aut = array("i", [0]) * len(data)
        assert (
            fn(
                len(data),
                data.buffer_info()[0],
                canonical.buffer_info()[0],
                aut.buffer_info()[0],
            )
            == 0
        )
        classes = set(canonical)
        if expected is None:
            expected = classes
        assert expected == classes and len(classes) == 1295600
        if key != "verifier":
            assert len(classes) == len(data)
        orders = dict(zip(canonical, aut))
        labelled = sum(factorial(7) // a for a in orders.values())
        assert labelled == 6328684392
        digest = sha256(array("Q", sorted(classes)).tobytes()).hexdigest()
        report[key] = dict(
            rows=len(data),
            unique=len(classes),
            duplicate_rows=len(data) - len(classes),
            missing=len(expected - classes),
            extra=len(classes - expected),
            labelled=labelled,
            canonical_sha256=digest,
        )
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    assert sys.byteorder == "little" and array("Q").itemsize == 8
    p = ArgumentParser()
    p.add_argument("mode", choices=["lv", "verifier", "compare"])
    p.add_argument("work", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--library", type=Path)
    a = p.parse_args()
    if a.mode == "lv":
        emit_lv(a.source, a.work)
    elif a.mode == "verifier":
        emit_verifier(a.work)
    else:
        print(json.dumps(compare(a.work, a.library), indent=2))
