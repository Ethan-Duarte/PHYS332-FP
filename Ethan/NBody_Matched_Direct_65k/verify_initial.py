"""Check the frozen 20-degree encounter before starting the project direct solver."""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys
import numpy as np

EXPECTED = "0ff5635fb41d99b3c33ba7e81e1abfde0b41cb157d001a284cb7d8ec9e930b64"
TREE = "7b4fbf5defc2eedef45f9069728476c3c40ba10cb7b92760e97282754d3e6b81"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def first_zeno_state(path):
    # Barnes' filestruct.c: magic, NUL-terminated type/tag, optional int dimensions.
    # Read only through the end of the first SnapShot. Preserve the stored precision.
    sizes = {"a":"u1", "c":"u1", "b":"u1", "s":"i2", "i":"i4", "f":"f4", "d":"f8"}
    stack, data = [], {}
    with path.open("rb") as f:
        def word():
            buf = bytearray()
            while len(buf) <= 255:
                c = f.read(1)
                if c == b"\0":
                    return buf.decode("ascii")
                require(c, "Incomplete Zeno item header")
                buf.extend(c)
            raise ValueError("Invalid Zeno tag")
        while True:
            magic = f.read(2)
            require(len(magic) == 2, "Full first snapshot missing")
            order = "<" if int.from_bytes(magic, "little") in (0x992,0xb92) else ">"
            flag = struct.unpack(order+"H", magic)[0]
            require(flag in (0x992,0xb92), "Unrecognized Zeno record")
            typ = word()
            if typ == ")":
                if stack.pop() == "SnapShot":
                    return data
                continue
            tag = word()
            if typ == "(":
                stack.append(tag)
                continue
            shape = []
            if flag == 0xb92:
                while True:
                    k = struct.unpack(order+"i", f.read(4))[0]
                    if k == 0:
                        break
                    require(k > 0 and len(shape) < 8, "Invalid Zeno dimensions")
                    shape.append(k)
            dt = np.dtype(order+sizes[typ])
            count = math.prod(shape)
            if stack[-2:] in (["SnapShot","Particles"],["SnapShot","Parameters"]) and tag in {"Time","NBody","Mass","Position","Velocity"}:
                a = np.fromfile(f, dtype=dt, count=count)
                require(a.size == count, "Truncated Zeno array")
                data[tag] = a.reshape(tuple(shape))
            else:
                f.seek(count * dt.itemsize, 1)

def main():
    root = Path(sys.argv[1])
    config = json.loads((root/"config.json").read_text())
    receipt = json.loads((root/"completion.json").read_text())
    require(config["initial_sha256"] == EXPECTED and config["tree_sha256"] == TREE,
            "This is not the first 65,536-particle report baseline.")
    require(receipt["frames"] == 209 and receipt["end_t"] == 3.25 and receipt["initial_exact"] and receipt["masses_checked_all_frames"],
            "Unexpected Barnes-Hut completion receipt")
    settings = dict(s.split("=",1) for s in config["command"][1:] if "=" in s)
    for key, val in {"dtime":1/512,"dtout":1/64,"eps":0.0075,"theta":0.5,"tstop":3.25}.items():
        require(float(settings[key]) == val, "Unexpected tree setting: "+key)
    src = root/"initial_particles.npz"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    with np.load(src, allow_pickle=False) as z:
        x, v, m, g, c = (z[k] for k in ("x","v","m","galaxy","component"))
        if x.shape == (1,65536,3): x, v = x[0], v[0]
        require(x.shape == v.shape == (65536,3) and m.shape == c.shape == g.shape == (65536,), "Wrong initial array shapes")
        require("t" not in z or np.array_equal(np.asarray(z["t"]).reshape(-1),[0.]), "Initial time must be zero")
    require(np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(m).all() and (m>0).all(),"Invalid phase space or masses")
    for host in (0,1):
        for comp, (n, mass) in enumerate(((12288,.1875),(4096,.0625),(16384,1.0))):
            mask = (g==host)&(c==comp)
            require(mask.sum()==n and np.isclose(m[mask].sum(dtype=float),mass,rtol=1e-6,atol=0),"Component counts/masses differ")
    if digest != EXPECTED:
        # The manifest can fingerprint the native input instead of its NPZ packaging.
        # Require exact equality of every coordinate, velocity and mass to frame zero.
        state = first_zeno_state(root/"encounter.snap")
        require(state["Time"].item()==0 and state["NBody"].item()==65536,"Wrong native initial frame")
        for key, field in [("Position",x),("Velocity",v),("Mass",m)]:
            np.testing.assert_array_equal(state[key],field,err_msg=f"{key}: NPZ differs from full tree frame zero")
        proof = "exact full native frame-zero comparison"
    else:
        proof = "accepted initial archive SHA-256"
    print("Verified 65,536 particles and original settings via", proof, flush=True)
    print("Local initial_particles.npz SHA-256:", digest, flush=True)

if __name__ == "__main__":
    main()
