#!/usr/bin/env python3
"""Which kernels of a built library read global memory through read-only loads before their grid-dependency wait.

Under a programmatic dependent launch a kernel runs while the kernels before it in its stream still do, and only its
griddepcontrol.wait (ACQBULK in SASS) orders its reads after theirs. ptxas issues the loads of a const __restrict__
pointer as non-coherent ones (LDG.E.CONSTANT) and may move them above that wait wherever their address is known before
it. For weights that is the point; for anything an earlier kernel writes it is a race. This lists, per kernel, the
parameters (by position in the signature) whose pointers address those early loads, so a kernel's activations among
them stand out.

  tools/pdl_audit.py build/libdromos_kernels.so [--arch sm_120] [--kernel REGEX]

Needs cuobjdump (and c++filt for readable names).
"""
import argparse
import collections
import re
import shutil
import subprocess
import sys


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True).stdout


def param_offsets(elf):
    """Per kernel: parameter offset -> (ordinal, size), and the parameter bank's base in constant bank 0."""
    params = collections.defaultdict(dict)
    bases = collections.Counter()
    kernel, cbank = None, False
    for line in elf.splitlines():
        m = re.search(r"\.nv\.info\.(\S+)", line)
        if m:
            kernel = m.group(1)
            continue
        m = re.search(r"Ordinal\s*:\s*(0x[0-9a-f]+)\s+Offset\s*:\s*(0x[0-9a-f]+)\s+Size\s*:\s*(0x[0-9a-f]+)", line)
        if m and kernel:
            ordinal, offset, size = (int(x, 16) for x in m.groups())
            params[kernel][offset] = (ordinal, size)
            continue
        if "EIATTR_PARAM_CBANK" in line:
            cbank = True
            continue
        m = re.search(r"Value:\s+0x[0-9a-f]+ (0x[0-9a-f]+)\s*$", line)
        if m and cbank:
            bases[int(m.group(1), 16) & 0xFFFF] += 1  # the low half is the bank offset, the high half the size
            cbank = False
    return params, (bases.most_common(1)[0][0] if bases else 0x380)


REG = re.compile(r"\b(U?R\d+)\b")
INS = re.compile(r"\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)\s+(.*?)\s*;")


def audit(lines, offsets, base):
    """The parameters feeding read-only loads before the first ACQBULK, with a count of loads each."""
    wait = next((i for i, l in enumerate(lines) if "ACQBULK" in l), None)
    if wait is None:
        return None

    def name(cofs):
        rel = cofs - base
        for off, (ordinal, size) in offsets.items():
            if off <= rel < off + max(size, 1):
                return f"p{ordinal}" if size >= 8 else None  # pointers and structs of them, not the scalars
        return None

    origin = {}  # register -> the parameters its value derives from
    found = collections.Counter()
    for line in lines[:wait]:
        m = INS.search(line)
        if not m:
            continue
        op, args = m.group(1), m.group(2)
        consts = [int(x, 16) for x in re.findall(r"c\[0x0\]\[(0x[0-9a-f]+)\]", args)]
        args = re.sub(r"desc\[\w+\]", "", args)
        operands = [a.strip() for a in args.split(",")]
        derived = set()
        for a in operands[1:]:
            for r in REG.findall(a):
                derived |= origin.get(r, set())
        derived |= {n for n in map(name, consts) if n}
        if op.startswith(("LDG", "LD.", "LDS", "LDL")):
            addr = re.search(r"\[(U?R\d+)", args)
            if "CONSTANT" in op and addr:
                for p in origin.get(addr.group(1), set()) or {"?"}:
                    found[p] += 1
            derived = set()  # a loaded value carries no parameter
        dst = REG.match(operands[0]) if operands else None
        if not dst:
            continue
        reg = dst.group(1)
        prefix, n = re.match(r"(U?R)(\d+)", reg).groups()
        width = 4 if ".128" in op else 2 if (".64" in op or "WIDE" in op) else 1
        for i in range(width):
            origin[f"{prefix}{int(n) + i}"] = derived
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("library")
    ap.add_argument("--arch", default=None, help="the SASS architecture to read (default: the first in the file)")
    ap.add_argument("--kernel", default=None, help="only kernels whose demangled name matches this regex")
    a = ap.parse_args()
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    sass = run(cuobjdump, "-sass", a.library)
    offsets, base = param_offsets(run(cuobjdump, "-elf", a.library))
    demangle = shutil.which("c++filt")

    arch, kernel, lines, results = None, None, [], []

    def finish():
        if kernel and (a.arch is None or arch == a.arch):
            found = audit(lines, offsets.get(kernel, {}), base)
            if found:
                results.append((kernel, found))

    for line in sass.splitlines():
        m = re.search(r"arch = (sm_\d+\w*)", line)
        if m:
            arch = m.group(1)
            if a.arch is None:
                a.arch = arch
        m = re.search(r"Function : (\S+)", line)
        if m:
            finish()
            kernel, lines = m.group(1), []
            continue
        if kernel:
            lines.append(line)
    finish()

    names = [k for k, _ in results]
    if demangle and names:
        names = run(demangle, *names).splitlines() if len(names) < 2000 else names
    shown = 0
    for (mangled, found), pretty in zip(results, names):
        if a.kernel and not re.search(a.kernel, pretty):
            continue
        shown += 1
        print(f"{pretty}\n    " + ", ".join(f"{p} x{n}" for p, n in sorted(found.items())))
    print(f"{shown} kernels with read-only loads before their wait ({a.arch})", file=sys.stderr)


if __name__ == "__main__":
    main()
