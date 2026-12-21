#!/usr/bin/env python3
import sys, numpy as np
sys.path.insert(0, '/deeplink/songyzhang/spatialrt/verifier')
from common import (AscendSession, constant_probe_expected_depth_m, lf_render,
                    make_robot_mesh, pack_probes_rgb_for_ascend, _ptr)

NEW_SO = '/deeplink/songyzhang/spatialrt/verifier/build_current/libspatialrt_ascend910b.so'
OLD_SO = '/deeplink/songyzhang/spatialrt/verifier/build_prev_sfuv/libspatialrt_ascend910b.so'
sess = AscendSession(so_path=NEW_SO, device_id=0)
ok_all = True

def record(name, ok, **info):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}", flush=True)

# ---------- 1) Per-face unique RGB + unique radial depth across S (incl. odd/small) ----------
H = W = 48
fov = 20.0
cam_dirs = [
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),      # +X face 0
    (0.0, 0.0, 0.0, 0.0, 180.0, 0.0),    # -X face 1
    (0.0, 0.0, 0.0, 0.0, 90.0, 0.0),     # +Y face 2
    (0.0, 0.0, 0.0, 0.0, -90.0, 0.0),    # -Y face 3
    (0.0, 0.0, 0.0, 90.0, 0.0, 0.0),     # +Z face 4
    (0.0, 0.0, 0.0, -90.0, 0.0, 0.0),    # -Z face 5
]
face_rgb = [(20 + 30 * f, 70 + 25 * f, 230 - 25 * f) for f in range(6)]
face_depth_cm = [260.0 + 13.0 * f for f in range(6)]
for S in (1, 3, 5, 127, 128, 132):
    prgb = np.zeros((1, 6, S, S, 3), dtype=np.uint8)
    prad = np.zeros((1, 6, S, S), dtype=np.float32)
    for f in range(6):
        prgb[0, f, ...] = np.asarray(face_rgb[f], dtype=np.uint8)
        prad[0, f, ...] = face_depth_cm[f]
    ppos = np.zeros((1, 3), dtype=np.float32)
    sensor = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                         mesh=None, width=W, height=H, fov_deg=fov, exposure_scale=1.0,
                         contact_shadow=False)
    ok_s = True; detail = {}
    for f, cam in enumerate(cam_dirs):
        cams = np.asarray([cam], dtype=np.float32)
        out = sensor.render(cams)[0]
        exp_rgb = np.asarray(face_rgb[f], dtype=np.float32) / 255.0
        rgb_err = float(np.max(np.abs(out[..., :3].astype(np.float32) - exp_rgb[None, None, :])))
        exp_dep = constant_probe_expected_depth_m(H, W, fov_deg=fov, radial_depth_m=face_depth_cm[f] / 100.0)
        dep_err = float(np.max(np.abs(out[..., 3].astype(np.float32) - exp_dep)))
        ok_f = bool(np.isfinite(out).all() and rgb_err <= 0.003 and dep_err <= 0.003)
        ok_s = ok_s and ok_f
        detail[f"f{f}"] = {"rgb_err": round(rgb_err, 5), "dep_err": round(dep_err, 5), "pass": ok_f}
    record(f"face_unique_rgb_depth_S{S}", ok_s, **detail)

# ---------- 2) Direct C-ABI packed layout across all faces at S=127 ----------
S = 127
prgb = np.zeros((1, 6, S, S, 3), dtype=np.uint8)
prad = np.zeros((1, 6, S, S), dtype=np.float32)
for f in range(6):
    prgb[0, f, ...] = np.asarray(face_rgb[f], dtype=np.uint8)
    prad[0, f, ...] = face_depth_cm[f]
ppos = np.zeros((1, 3), dtype=np.float32)
prgb_p = pack_probes_rgb_for_ascend(prgb)
d_ppos, d_prgb, d_prad = sess.buf(ppos), sess.buf(np.ascontiguousarray(prgb_p)), sess.buf(prad)
d_cams = sess.buf(np.asarray(cam_dirs, dtype=np.float32))
out_abi = sess.empty((6, H, W, 4), np.float16)
pv = sess.empty((64,), np.uint8)
lf_render(sess, v_pos=None, v_nrm=None, v_col=None, v_link=None, tris=None,
          probes_pos=d_ppos, probes_rgb=d_prgb, probes_rad=d_prad, poses=None, cams=d_cams,
          out=out_abi, V=0, T=0, L=0, W=W, H=H, P=1, S=S, N_cams=6, fov_deg=fov, exp_scale=1.0,
          shadow_mode=0, mode=1, cams_per_world=1, pv=pv)
sess.rt.synchronize()
arr = out_abi.to_numpy(shape=(6, H, W, 4), dtype=np.float16)
ok_abi = True
for f in range(6):
    exp_rgb = np.asarray(face_rgb[f], dtype=np.float32) / 255.0
    rgb_err = float(np.max(np.abs(arr[f, ..., :3].astype(np.float32) - exp_rgb[None, None, :])))
    exp_dep = constant_probe_expected_depth_m(H, W, fov_deg=fov, radial_depth_m=face_depth_cm[f] / 100.0)
    dep_err = float(np.max(np.abs(arr[f, ..., 3].astype(np.float32) - exp_dep)))
    ok_abi = ok_abi and np.isfinite(arr[f]).all() and rgb_err <= 0.003 and dep_err <= 0.003
record("raw_c_abi_face_unique_S127", ok_abi)

# ---------- 3) Odd/non-square resolution + small odd S (Mode B) ----------
Wn, Hn = 130, 98
S = 127
prgb = np.full((1, 6, S, S, 3), (77, 155, 210), dtype=np.uint8)
prad = np.full((1, 6, S, S), 310.0, dtype=np.float32)
ppos = np.zeros((1, 3), dtype=np.float32)
sensor = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                     mesh=None, width=Wn, height=Hn, fov_deg=fov, exposure_scale=1.0,
                     contact_shadow=False)
out = sensor.render(np.zeros((1, 6), dtype=np.float32))[0]
exp_rgb = np.asarray((77, 155, 210), dtype=np.float32) / 255.0
rgb_err = float(np.max(np.abs(out[..., :3].astype(np.float32) - exp_rgb[None, None, :])))
exp_dep = constant_probe_expected_depth_m(Hn, Wn, fov_deg=fov, radial_depth_m=3.10)
dep_err = float(np.max(np.abs(out[..., 3].astype(np.float32) - exp_dep)))
record("mode_b_odd_res_S127", bool(np.isfinite(out).all() and rgb_err <= 0.003 and dep_err <= 0.003),
       rgb_err=round(rgb_err, 5), dep_err=round(dep_err, 5))

# ---------- 4) DR partial-argument old/new parity + validation ----------
def run_dr(session, S, mask, oak=False):
    rng = np.random.default_rng(123)
    P = 4
    ppos = np.stack([rng.uniform(-30, 30, P), rng.uniform(-30, 30, P), rng.uniform(40, 80, P)], axis=1).astype(np.float32)
    prgb = rng.integers(0, 256, size=(P, 6, S, S, 3), dtype=np.uint8)
    prad = np.full((P, 6, S, S), 220.0, dtype=np.float32)
    mesh = make_robot_mesh(L=12)
    if oak:
        mesh = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mesh.items()}
        mesh["v_col"][:, 3] = -2.0
        # need tris covering oak vertices (all) -> oak tabletop style
    if S <= 128:
        prgb = pack_probes_rgb_for_ascend(prgb)
    cams = np.asarray([[0.0, 0.0, 70.0, -90.0, 0.0, 0.0]], dtype=np.float32)
    poses = np.zeros((1, 12, 7), dtype=np.float32); poses[..., 6] = 1.0
    ci = np.asarray([[42.0, 31.0, 30.5]], dtype=np.float32)
    lm = np.zeros((1, 12, 4), dtype=np.float32); lm[0, :, :3] = 1.0; lm[0, :, 3] = -1.15
    lm[0, 2, :3] = [0.8, 0.2, 0.1]; lm[0, 2, 3] = 0.28
    wl = np.asarray([[0.25, -0.35, 0.9, 0.93]], dtype=np.float32)
    wt = np.asarray([[1.0, 10.0, -20.0, 1.1, 0.6, 0.4, 0.25, 0.7]], dtype=np.float32)
    W2 = H2 = 48
    V, T, L = len(mesh["v_pos"]), len(mesh["tris"]), 12
    bufs = {k: session.buf(np.ascontiguousarray(a)) for k, a in [
        ("vp", mesh["v_pos"]), ("vn", mesh["v_nrm"]), ("vc", mesh["v_col"]),
        ("vl", mesh["v_link"]), ("tr", mesh["tris"]), ("pp", ppos), ("pr", prgb),
        ("pd", prad), ("po", poses), ("ca", cams), ("ci", ci), ("lm", lm),
        ("wl", wl), ("wt", wt)]}
    out = session.empty((1, H2, W2, 4), np.float16)
    pv = session.empty((max(64, V * 32),), np.uint8)
    args = [0] * 4
    for idx, bit in enumerate((1, 2, 4, 8)):
        args[idx] = _ptr(bufs["ci" if idx == 0 else ("lm" if idx == 1 else ("wl" if idx == 2 else "wt"))]) if (mask & bit) else 0
    rc = session.rt.fn_lightfield_dr(
        _ptr(bufs["vp"]), _ptr(bufs["vn"]), _ptr(bufs["vc"]), _ptr(bufs["vl"]), _ptr(bufs["tr"]),
        _ptr(bufs["pp"]), _ptr(bufs["pr"]), _ptr(bufs["pd"]), _ptr(bufs["po"]), _ptr(bufs["ca"]),
        0, _ptr(pv), 0, 0, _ptr(out),
        P, S, 1, V, T, L, W2, H2, 78.0, 0.98, 1, 1, 1,
        args[0], args[1], args[2], args[3], session.rt.stream)
    if rc != 0:
        raise RuntimeError(f"DR render mask={mask} S={S} rc={rc}")
    session.rt.synchronize()
    return out.to_numpy(shape=(1, H2, W2, 4), dtype=np.float16)

s_old = AscendSession(so_path=OLD_SO, device_id=0)
ok_dr = True
for S in (128, 160):
    for mask in (1, 2, 4, 8, 15):
        a_old = run_dr(s_old, S, mask, oak=(mask & 8) != 0)
        a_new = run_dr(sess, S, mask, oak=(mask & 8) != 0)
        same = bool(np.array_equal(a_old.view(np.uint16), a_new.view(np.uint16)))
        ok_dr = ok_dr and same
        if not same:
            print(f"  DR parity mismatch S={S} mask={mask}")
record("dr_partial_args_old_new_parity", ok_dr)

# DR validation edge cases on current Sensor (S=128 capsule)
prgb0 = np.zeros((1, 6, 128, 128, 3), dtype=np.uint8)
prgb0[..., 0] = 100
prad0 = np.full((1, 6, 128, 128), 300.0, dtype=np.float32)
ppos0 = np.zeros((1, 3), dtype=np.float32)
mesh0 = make_robot_mesh(L=12)
sensor0 = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos0, probes_rgb_u8=prgb0, probes_rad_cm=prad0,
                      mesh=mesh0, width=48, height=48, fov_deg=78.0, exposure_scale=1.0,
                      contact_shadow=True)
try:
    import torch, torch_npu
    dev = 'npu:0'
    cams1 = torch.zeros((1, 6), dtype=torch.float32, device=dev)
    cams2 = torch.zeros((2, 6), dtype=torch.float32, device=dev)
    def rejects(name, fn):
        try:
            fn()
        except ValueError:
            return True
        except Exception as e:
            print(f"  {name} unexpected exception {e!r}")
            return False
        print(f"  {name} NOT rejected")
        return False
    checks = {}
    checks["cpu"] = rejects("cpu", lambda: sensor0.render(cams1, cam_intrinsics=torch.zeros((1, 3))))
    nc = torch.zeros((1, 6), dtype=torch.float32, device=dev)[:, ::2]
    checks["noncontig"] = rejects("noncontig", lambda: sensor0.render(cams1, cam_intrinsics=nc))
    checks["dtype"] = rejects("dtype", lambda: sensor0.render(
        cams1, cam_intrinsics=torch.zeros((1, 3), dtype=torch.float16, device=dev)))
    checks["bad_tail"] = rejects("bad_tail", lambda: sensor0.render(
        cams1, world_light_dr=torch.zeros((1, 3), dtype=torch.float32, device=dev)))
    checks["first_dim"] = rejects("first_dim", lambda: sensor0.render(
        cams2, cam_intrinsics=torch.zeros((1, 3), dtype=torch.float32, device=dev)))
    checks["link_L"] = rejects("link_L", lambda: sensor0.render(
        cams1, link_mat_dr=torch.zeros((1, 11, 4), dtype=torch.float32, device=dev)))
    record("dr_validation_edges", all(checks.values()), **checks)
except Exception as e:
    record("dr_validation_edges", False, error=repr(e))

# ---------- 5) Dynamic + shadow + oak at odd S=127 ----------
rng = np.random.default_rng(3)
S = 127
prgb = rng.integers(0, 256, size=(1, 6, S, S, 3), dtype=np.uint8)
prad = np.full((1, 6, S, S), 240.0, dtype=np.float32)
ppos = np.zeros((1, 3), dtype=np.float32)
mesh = make_robot_mesh(L=12)
mesh_oak = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mesh.items()}
mesh_oak["v_col"][:, 3] = -2.0
poses = np.zeros((1, 12, 7), dtype=np.float32); poses[..., 6] = 1.0
poses[0, 9, :3] = [0.0, 0.0, 25.0]
cams = np.asarray([[0.0, 0.0, 70.0, -90.0, 0.0, 0.0]], dtype=np.float32)
outs = {}
for tag, m in [("static", None), ("dyn", mesh), ("oak", mesh_oak)]:
    sensor = sess.Sensor(rt=sess.rt, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad,
                         mesh=m, width=48, height=48, fov_deg=78.0, exposure_scale=1.0,
                         contact_shadow=True)
    o = sensor.render(cams, poses=poses if m is not None else None)
    outs[tag] = o
ok_dyn = (np.isfinite(outs["static"]).all() and np.isfinite(outs["dyn"]).all() and np.isfinite(outs["oak"]).all()
          and not np.array_equal(outs["static"].view(np.uint16), outs["dyn"].view(np.uint16)))
record("odd_S127_static_dynamic_oak", bool(ok_dyn))

print("VALIDATE_FUNCTIONAL_MORE", "PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)
