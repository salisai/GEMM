"""Run a GEMM kernel on one Modal H100 and save NEW results/<kernel>.csv and plots/<kernel>.png, and append its README section (never overwrites).

    modal run run.py --kernel naive        # cuBLAS is always timed and profiled next to it
    modal run run.py --kernel cublas
    modal run run.py --kernel all
"""
import csv
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE = "/root/gemm"
SIZES = [4096, 8192]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential")
    # cu128 wheel so torch's CUDA matches the image's nvcc 12.8 (cpp_extension checks this)
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "pandas", "matplotlib", "ninja", "nvidia-ml-py")
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_extensions", "TORCH_CUDA_ARCH_LIST": "9.0a"})
    .add_local_dir(ROOT / "kernels", f"{REMOTE}/kernels")
    .add_local_file(ROOT / "bench.py", f"{REMOTE}/bench.py")
)
cache = modal.Volume.from_name("gemm-torch-ext-cache", create_if_missing=True)  # compiled kernels
app = modal.App("h100-gemm", image=image)

# Only the Nsight Compute metrics used in the README tables (+ the WarpStateStats section for stall reasons).
NCU_METRICS = [
    "gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "launch__registers_per_thread", "launch__shared_mem_per_block_dynamic", "launch__shared_mem_per_block_static",
    "launch__grid_size", "launch__block_size",
]
NAN = float("nan")


def sh(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return f"$ {' '.join(map(str, cmd))}\n{p.stdout}{p.stderr}", p.returncode


def ncu_profile(kernel, S):
    """Profile one call of `kernel` at size S; return {metric: value} for the main (longest) GPU kernel."""
    rep = Path(f"/tmp/ncu_{kernel}_{S}.ncu-rep")
    log, rc = sh(["ncu", "--clock-control", "none", "--section", "WarpStateStats",
                  "--metrics", ",".join(NCU_METRICS), "--profile-from-start", "off", "-f", "-o", str(rep.with_suffix("")),
                  sys.executable, "bench.py", "--ncu-target", kernel, str(S)], cwd=REMOTE)
    if rc != 0 or not rep.exists():
        return {}, log
    raw = subprocess.run(["ncu", "--import", str(rep), "--page", "raw", "--csv", "--print-units", "base"],
                         capture_output=True, text=True).stdout
    rows = [r for r in csv.reader(io.StringIO(raw)) if r and not r[0].startswith("==")]
    if len(rows) < 3:
        return {}, log
    header, data = rows[0], rows[2:]
    col = {n: i for i, n in enumerate(header)}

    def num(r, n):
        try:
            return float(r[col[n]].replace(",", ""))
        except (KeyError, ValueError):
            return NAN

    main = max(data, key=lambda r: num(r, "gpu__time_duration.sum"))
    m = {n: num(main, n) for n in header}
    m["kernel_name"] = main[col["Kernel Name"]] if "Kernel Name" in col else "?"
    pre, post = "smsp__average_warps_issue_stalled_", "_per_issue_active.ratio"
    stalls = sorted(((n[len(pre):-len(post)], v) for n, v in m.items()
                     if n.startswith(pre) and n.endswith(post) and v == v), key=lambda p: -p[1])
    m["top_stalls"] = ", ".join(f"{n} {v:.1f}" for n, v in stalls[:3]) or "n/a"
    return m, log


def f(v, nd=1):
    return "n/a" if v != v else f"{v:.{nd}f}"


def tables_md(kernel, rows, tele, ncu):
    """The four README tables for one kernel, with cuBLAS rows next to it for comparison."""
    ks = [kernel] if kernel == "cublas" else [kernel, "cublas"]
    L = ["| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |", "|---|---:|---:|---:|---:|---:|"]
    for k in ks:
        for r in (r for r in rows if r["kernel"] == k):
            L.append(f"| `{k}` | {r['M']} | {float(r['ms']):.4f} | {float(r['tflops']):.1f} | "
                     f"{float(r['pct_of_cublas']):.1f}% | {r['max_rel_err']} |")
    L += ["", "**GPU while timing** (NVML, sampled every ~5 ms during the kept rounds)", "",
          "| timed | SM clock min / median (MHz) | power max (W) | temp max (°C) | throttle reasons |",
          "|---|---:|---:|---:|---|"]
    for k in ks:
        for S in SIZES:
            t = tele.get(f"{k} {S}")
            if t:
                L.append(f"| `{k} {S}` | {t['sm_clock_min']} / {t['sm_clock_median']} | {t['power_max_w']} | "
                         f"{t['temp_max_c']} | {t['throttle']} |")
    keys = [(k, S) for k in ks for S in SIZES if ncu.get((k, S))]
    if keys:
        L += ["", "**Nsight Compute: how busy** (% of peak)", "",
              "| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, S in keys:
            m = ncu[(k, S)]
            dram = m.get("dram__bytes_read.sum", NAN) + m.get("dram__bytes_write.sum", NAN)
            L.append(f"| `{k}` | {S} | {f(m.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', NAN))} | "
                     f"{f(m.get('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active', NAN))} | "
                     f"{f(m.get('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed', NAN))} | "
                     f"{f(m.get('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed', NAN))} | "
                     f"{f(m.get('lts__t_sector_hit_rate.pct', NAN))} | "
                     f"{f(m.get('sm__warps_active.avg.pct_of_peak_sustained_active', NAN))} | "
                     f"{f(2.0 * S ** 3 / dram, 0) if dram > 0 else 'n/a'} |")
        L += ["", "**Nsight Compute: launch and stalls**", "",
              "| kernel | size | GPU kernel name | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) "
              "| grid × block | top 3 stalls (warps per issued instr) |",
              "|---|---:|---|---:|---:|---:|---:|---|---|"]
        for k, S in keys:
            m = ncu[(k, S)]
            smem = m.get("launch__shared_mem_per_block_dynamic", 0) + m.get("launch__shared_mem_per_block_static", 0)
            name = m["kernel_name"] if len(m["kernel_name"]) <= 60 else m["kernel_name"][:57] + "..."
            L.append(f"| `{k}` | {S} | `{name}` | {f(m.get('gpu__time_duration.sum', NAN) / 1e3)} | "
                     f"{f(m.get('sm__cycles_elapsed.avg.per_second', NAN) / 1e6, 0)} | "
                     f"{f(m.get('launch__registers_per_thread', NAN), 0)} | {f(smem / 1024, 0)} | "
                     f"{f(m.get('launch__grid_size', NAN), 0)} × {f(m.get('launch__block_size', NAN), 0)} | "
                     f"{m['top_stalls']} |")
        L += ["", "_ncu runs with `--clock-control none` (clock locking is not allowed on Modal), "
                  "so ncu times are not the official times._"]
    return "\n".join(L)


@app.function(gpu="H100!", volumes={"/cache": cache}, timeout=3600)  # "H100!": never upgraded to an H200
def bench(kernel: str, run_id: str):
    sys.path.insert(0, REMOTE)
    import bench as b

    log = [sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,power.max_limit", "--format=csv"])[0]]
    o, rc = sh([sys.executable, "bench.py", "--kernel", kernel, "--out-dir", "/tmp/out", "--run-id", run_id], cwd=REMOTE)
    log.append(o)
    cache.commit()
    if rc != 0:
        return {"rc": rc, "log": "\n".join(log)}

    names = b.kernel_order() if kernel == "all" else [kernel]
    profiled = ["cublas"] + [n for n in names if n != "cublas"]
    ncu = {}
    for k in profiled:
        for S in SIZES:
            ncu[(k, S)], o = ncu_profile(k, S)
            if not ncu[(k, S)]:
                log.append(f"ncu failed for {k} {S}:\n{o}")
    rows = list(csv.DictReader(open("/tmp/out/results.csv")))
    tele = json.loads(Path("/tmp/out/telemetry.json").read_text())
    return {"rc": 0, "log": "\n".join(log), "csv": Path("/tmp/out/results.csv").read_text(),
            "tables": {k: tables_md(k, rows, tele, ncu) for k in names}}


@app.local_entrypoint()
def main(kernel: str = "cublas"):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    res = bench.remote(kernel, run_id)
    print(res["log"])
    if res["rc"] != 0:
        print(f"bench failed (exit {res['rc']}), nothing saved")
        return
    for k, md in res["tables"].items():
        print(f"\n===== {k} =====\n{md}")

    sys.path.insert(0, str(ROOT))
    import bench as b
    # new files every run, never overwrite: results/<kernel>.csv, plots/<kernel>.png (+ _<run_id> if taken)
    # the plot shows only this kernel's bars; cuBLAS appears as the % in the labels
    csv_path = b.new_path(b.RESULTS_DIR, kernel, ".csv", run_id)
    csv_path.write_text(res["csv"].strip() + "\n", encoding="utf-8")
    print(f"saved {csv_path.relative_to(ROOT)}")
    plot_path = b.new_path(b.PLOTS_DIR, kernel, ".png", run_id)
    b.plot(plot_path, kernel, csv_path)
    b.add_to_readme(res["tables"], plot_path)
