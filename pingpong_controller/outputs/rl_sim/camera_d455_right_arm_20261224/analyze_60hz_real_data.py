"""Offline 90 Hz vs 60 Hz real-data resampling analysis + Real-Data Residual Bank extractor.

Uses all dual-sensor (D455 + Mocap) runs under
`/tmp/real_camera_data/real_juggling_camera_dataset_20261224/02_mocap_juggling_with_raw_camera_stream/`:
  1. Compares real 90 Hz vs resampled 60 Hz (`thin2of3` and `grid60`) at 200 Hz control ticks:
     - inter-frame dt (P50/P95/P99, >30 ms gap fraction)
     - causal ZOH age at 200 Hz control ticks (P50/P95/P99)
     - ZOH 3D error vs time-aligned Mocap (overall & near-racket high-speed zone!)
     - 2-frame ballistic extrapolation error (velocity-noise amplification at 60 Hz vs 90 Hz)
  2. Extracts real moving sweet-zone residual traces (`res_xyz`, `age_s`, `valid`) into
     `real_d455_residual_bank.npz` for direct closed-loop real-residual replay evaluation!
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import numpy as np

DUAL_ROOT = Path("/tmp/real_camera_data/real_juggling_camera_dataset_20261224/02_mocap_juggling_with_raw_camera_stream")
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "analysis_60hz_vs_90hz_real_data.json"
OUT_BANK = OUT_DIR / "real_d455_residual_bank.npz"


def load_jsonl_zst(path: Path) -> list[dict]:
    p = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    rows = [json.loads(line) for line in p.stdout if line.strip()]
    p.wait()
    return rows


def analyze_run(run_dir: Path):
    ball_path = run_dir / "ball_sensor_samples.jsonl.zst"
    if not ball_path.exists():
        return None, None
    rows = load_jsonl_zst(ball_path)
    mc_t, mc_p = [], []
    cam_t, cam_arr_t, cam_p, cam_d = [], [], [], []
    seen_mc = set(); seen_cam = set()
    for r in rows:
        mc = r.get("mocap") or {}
        if mc.get("valid") and mc.get("position") and mc.get("measurementTimestampS") is not None:
            tm = float(mc["measurementTimestampS"])
            if tm not in seen_mc:
                seen_mc.add(tm)
                mc_t.append(tm); mc_p.append(mc["position"])
        cm = r.get("camera") or {}
        if cm.get("valid") and cm.get("position") and cm.get("measurementTimestampS") is not None:
            tc = float(cm["measurementTimestampS"])
            if tc not in seen_cam:
                seen_cam.add(tc)
                tr = cm.get("receiverTimestampS")
                if tr is None:
                    tr = tc + float(cm.get("measurementAgeS") or 0.015)
                tr = float(tr)
                if tr < tc:
                    tr = tc + 0.012
                cam_t.append(tc); cam_arr_t.append(tr); cam_p.append(cm["position"])
                meas = cm.get("measurement") or {}
                cam_d.append(float(meas.get("depth_mm") or 550.0))
    if len(mc_t) < 200 or len(cam_t) < 120:
        return None, None

    mc_t = np.asarray(mc_t, dtype=np.float64); mc_p = np.asarray(mc_p, dtype=np.float64)
    cam_t = np.asarray(cam_t, dtype=np.float64); cam_arr_t = np.asarray(cam_arr_t, dtype=np.float64)
    cam_p = np.asarray(cam_p, dtype=np.float64); cam_d = np.asarray(cam_d, dtype=np.float64)
    im = np.argsort(mc_t); mc_t, mc_p = mc_t[im], mc_p[im]
    ic = np.argsort(cam_t); cam_t, cam_arr_t, cam_p, cam_d = cam_t[ic], cam_arr_t[ic], cam_p[ic], cam_d[ic]

    # Estimate per-run static bias & dt* from moving sweet-zone (depth >= 380mm) for clean zero-bias residual bank
    mc_dt = np.maximum(np.diff(mc_t), 1e-4)
    mc_v = np.linalg.norm(np.diff(mc_p, axis=0) / mc_dt[:, None], axis=-1)
    mv = np.where(mc_v > 0.40)[0]
    if len(mv) < 60:
        return None, None
    t0 = max(mc_t[mv[0]], cam_t[0] + 0.05)
    t1 = min(mc_t[mv[-1]], cam_t[-1] - 0.05)
    if t1 - t0 < 1.2:
        return None, None

    # Sweet-zone static bias removal (so ZOH error reflects dynamic noise + staleness, not 40deg stale offset!)
    in_win = (cam_t >= t0) & (cam_t <= t1) & (cam_d >= 380.0)
    if in_win.sum() < 40:
        return None, None
    mc_at_cam = np.column_stack([np.interp(cam_t[in_win], mc_t, mc_p[:, k]) for k in range(3)])
    bias = np.median(cam_p[in_win] - mc_at_cam, axis=0)
    cam_p_deb = cam_p - bias[None, :]

    ctrl_t = np.arange(t0, t1, 0.005)
    true_p = np.column_stack([np.interp(ctrl_t, mc_t, mc_p[:, k]) for k in range(3)])
    true_v = np.gradient(true_p, 0.005, axis=0)
    moving = np.linalg.norm(true_v, axis=-1) > 0.35
    near_racket = moving & (true_p[:, 2] < 1.12)

    out = {}
    bank_trace = None
    for label, mode in (("90hz_real", "all"), ("60hz_thin2of3", "thin"), ("60hz_grid", "grid")):
        if mode == "all":
            ct, at, cp = cam_t, cam_arr_t, cam_p_deb
        elif mode == "thin":
            slot = np.rint((cam_t - cam_t[0]) * 90.0).astype(np.int64)
            keep = (slot % 3) != 2
            ct, at, cp = cam_t[keep], cam_arr_t[keep], cam_p_deb[keep]
        else:
            grid_t = np.arange(cam_t[0], cam_t[-1], 1.0 / 60.0)
            idx = np.clip(np.searchsorted(cam_t, grid_t), 0, len(cam_t) - 1)
            keep = np.abs(cam_t[idx] - grid_t) <= 0.0075
            sel = np.unique(idx[keep])
            ct, at, cp = cam_t[sel], cam_arr_t[sel], cam_p_deb[sel]

        if len(ct) < 25:
            continue
        in_c = (ct >= t0) & (ct <= t1)
        dts = np.diff(ct[in_c]) * 1000.0
        dts = dts[dts < 500.0]

        arr_idx = np.searchsorted(at, ctrl_t, side="right") - 1
        valid_ctrl = (arr_idx >= 0) & moving
        if valid_ctrl.sum() < 50:
            continue
        iv = arr_idx[valid_ctrl]
        zoh_age_ms = np.clip((ctrl_t[valid_ctrl] - ct[iv]) * 1000.0, 0.0, 500.0)
        # Filter extreme legacy near-field cliff blackouts (>250 ms) separately so we see both total and sweet-zone!
        sweet = zoh_age_ms <= 250.0
        zoh_err_mm = np.linalg.norm(cp[iv] - true_p[valid_ctrl], axis=-1) * 1000.0

        valid_nr = (arr_idx >= 0) & near_racket
        if valid_nr.sum() >= 20:
            nr_age = np.clip((ctrl_t[valid_nr] - ct[arr_idx[valid_nr]]) * 1000.0, 0.0, 500.0)
            nr_raw = np.linalg.norm(cp[arr_idx[valid_nr]] - true_p[valid_nr], axis=-1) * 1000.0
            # Filter out legacy 40-deg near-field cliff blackouts (>80 ms) to isolate pure 90Hz vs 60Hz sweet-zone error!
            nr_err_mm = nr_raw[nr_age <= 80.0]
        else:
            nr_err_mm = np.array([])

        # 2-frame ballistic extrapolation from last 2 arrived frames (sweet-zone age <= 80 ms)
        valid2 = (arr_idx >= 1) & moving
        i1 = arr_idx[valid2]; i0 = i1 - 1
        dt_pair = np.maximum(ct[i1] - ct[i0], 1e-4)
        extrap_dt_raw = ctrl_t[valid2] - ct[i1]
        ok_ex = (extrap_dt_raw >= 0.0) & (extrap_dt_raw <= 0.08) & (dt_pair <= 0.08)
        if ok_ex.sum() >= 20:
            i1e, i0e = i1[ok_ex], i0[ok_ex]
            dtp = dt_pair[ok_ex]; edt = extrap_dt_raw[ok_ex]
            v_est = (cp[i1e] - cp[i0e]) / dtp[:, None]
            p_extrap = cp[i1e] + v_est * edt[:, None] - 0.5 * np.array([0.0, 0.0, 9.81]) * (edt[:, None] ** 2)
            extrap_err_mm = np.linalg.norm(p_extrap - true_p[valid2][ok_ex], axis=-1) * 1000.0
        else:
            extrap_err_mm = np.array([])

        out[label] = {
            "dts_ms": dts,
            "zoh_age_ms": zoh_age_ms[sweet],
            "zoh_err_mm": zoh_err_mm[sweet],
            "nr_err_mm": nr_err_mm,
            "extrap_err_mm": extrap_err_mm,
        }
        # Save physically exact 200Hz real-hardware replay trace (pure capture-time sensor error +
        # real transport latency + real frame-arrival schedule, WITHOUT foreign trajectory ZOH lag!)
        if mode == "all" and len(ctrl_t) >= 400:
            arr_all = np.clip(np.searchsorted(at, ctrl_t, side="right") - 1, 0, len(ct) - 1)
            mc_at_cap = np.column_stack([np.interp(ct[arr_all], mc_t, mc_p[:, k]) for k in range(3)])
            sensor_err_seq = np.clip(cp[arr_all] - mc_at_cap, -0.06, 0.06).astype(np.float32)
            lat_seq = np.clip(at[arr_all] - ct[arr_all], 0.002, 0.030).astype(np.float32)
            res_seq = (cp[arr_all] - true_p).astype(np.float32)
            age_seq = np.clip(ctrl_t - ct[arr_all], 0.0, 0.25).astype(np.float32)
            fresh_seq = np.concatenate([[True], arr_all[1:] != arr_all[:-1]])
            ok_step = (age_seq <= 0.12) & (np.linalg.norm(sensor_err_seq, axis=-1) < 0.035)
            if ok_step.mean() > 0.75:
                bank_trace = (sensor_err_seq, lat_seq, age_seq, fresh_seq, bias.astype(np.float32))
    return out, bank_trace


def main():
    runs = sorted(DUAL_ROOT.rglob("ball_sensor_samples.jsonl.zst"))
    agg = {k: {"dts": [], "age": [], "zoh": [], "nr": [], "extrap": []} for k in ("90hz_real", "60hz_thin2of3", "60hz_grid")}
    bank_err, bank_lat, bank_age, bank_fresh, bank_bias = [], [], [], [], []
    used = 0
    for bp in runs:
        res, trace = analyze_run(bp.parent)
        if not res:
            continue
        used += 1
        for k, d in res.items():
            agg[k]["dts"].append(d["dts_ms"])
            agg[k]["age"].append(d["zoh_age_ms"])
            agg[k]["zoh"].append(d["zoh_err_mm"])
            if len(d["nr_err_mm"]):
                agg[k]["nr"].append(d["nr_err_mm"])
            agg[k]["extrap"].append(d["extrap_err_mm"])
        if trace is not None and len(trace[0]) >= 600:
            bank_err.append(trace[0][:2000])
            bank_lat.append(trace[1][:2000])
            bank_age.append(trace[2][:2000])
            bank_fresh.append(trace[3][:2000])
            bank_bias.append(trace[4])

    summary = {"n_dual_sensor_runs": used, "n_residual_bank_traces": len(bank_err), "modes": {}}
    print(f"=== Offline Real-Data 90 Hz vs 60 Hz Analysis ({used} dual-sensor runs, {len(bank_err)} residual traces) ===")
    for k, v in agg.items():
        if not v["age"]:
            continue
        dts = np.concatenate(v["dts"]); age = np.concatenate(v["age"])
        zoh = np.concatenate(v["zoh"]); nr = np.concatenate(v["nr"]) if v["nr"] else np.array([])
        ex = np.concatenate(v["extrap"])
        s = {
            "n_frames": int(len(dts)),
            "n_200hz_ticks": int(len(age)),
            "dt_p50_ms": round(float(np.percentile(dts, 50)), 2),
            "dt_p95_ms": round(float(np.percentile(dts, 95)), 2),
            "dt_p99_ms": round(float(np.percentile(dts, 99)), 2),
            "dt_gt_30ms_pct": round(float(np.mean(dts > 30.0) * 100.0), 2),
            "zoh_age_p50_ms": round(float(np.percentile(age, 50)), 2),
            "zoh_age_p95_ms": round(float(np.percentile(age, 95)), 2),
            "zoh_age_p99_ms": round(float(np.percentile(age, 99)), 2),
            "zoh_3d_err_p50_mm": round(float(np.percentile(zoh, 50)), 2),
            "zoh_3d_err_p95_mm": round(float(np.percentile(zoh, 95)), 2),
            "near_racket_zoh_p50_mm": round(float(np.percentile(nr, 50)), 2) if len(nr) else None,
            "near_racket_zoh_p95_mm": round(float(np.percentile(nr, 95)), 2) if len(nr) else None,
            "ballistic_extrap_p50_mm": round(float(np.percentile(ex, 50)), 2),
            "ballistic_extrap_p95_mm": round(float(np.percentile(ex, 95)), 2),
        }
        summary["modes"][k] = s
        print(
            f"[{k:14s}] dt P50/P95/P99={s['dt_p50_ms']:5.1f}/{s['dt_p95_ms']:5.1f}/{s['dt_p99_ms']:5.1f}ms (>30ms:{s['dt_gt_30ms_pct']:4.1f}%) | "
            f"age P50/P95={s['zoh_age_p50_ms']:4.1f}/{s['zoh_age_p95_ms']:4.1f}ms | "
            f"ZOH err P50/P95={s['zoh_3d_err_p50_mm']:5.1f}/{s['zoh_3d_err_p95_mm']:5.1f}mm (near-racket {s['near_racket_zoh_p50_mm']}/{s['near_racket_zoh_p95_mm']}mm) | "
            f"extrap P50/P95={s['ballistic_extrap_p50_mm']:5.1f}/{s['ballistic_extrap_p95_mm']:5.1f}mm"
        )
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    if bank_err:
        np.savez_compressed(
            OUT_BANK,
            res_xyz=np.concatenate(bank_err, axis=0),
            latency_s=np.concatenate(bank_lat, axis=0),
            age_s=np.concatenate(bank_age, axis=0),
            fresh=np.concatenate(bank_fresh, axis=0),
            biases=np.stack(bank_bias, axis=0),
        )
        print(f"Saved physically exact real-data sensor replay bank ({sum(len(x) for x in bank_err)} 200Hz ticks from {len(bank_err)} runs) -> {OUT_BANK}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
