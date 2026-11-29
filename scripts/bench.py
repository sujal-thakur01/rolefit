"""Sequential latency benchmark for RoleFit /api/search."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = ROOT / "evals" / "queries.json"
DEFAULT_OUT = ROOT / "evals" / "results" / "latency.json"


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        raise ValueError("Cannot compute percentile of empty list")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (p / 100.0) * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(percentile(values, 50), 2),
        "p95": round(percentile(values, 95), 2),
        "p99": round(percentile(values, 99), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "mean": round(statistics.mean(values), 2),
    }


def _run_cmd(args: list[str]) -> str | None:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=5, check=True)
        return res.stdout.strip()
    except Exception:
        return None


def collect_hardware(container: str) -> dict:
    host_cpu = (
        _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        or platform.processor()
        or "unknown"
    )
    host_cores_raw = _run_cmd(["sysctl", "-n", "hw.ncpu"])
    host_cores = int(host_cores_raw) if host_cores_raw and host_cores_raw.isdigit() else os.cpu_count()

    in_docker = False
    container_os = None
    container_arch = None
    container_cpus = None
    container_mem_limit_bytes: int | None = None
    container_cgroup_max: str | None = None
    docker_vm_mem_bytes: int | None = None

    inspect_raw = _run_cmd(["docker", "inspect", container])
    if inspect_raw:
        try:
            info_list = json.loads(inspect_raw)
            if info_list:
                c = info_list[0]
                in_docker = bool(c.get("State", {}).get("Running", False))
                mem_val = c.get("HostConfig", {}).get("Memory")
                if isinstance(mem_val, int):
                    container_mem_limit_bytes = mem_val
        except Exception:
            pass

    docker_info_raw = _run_cmd(["docker", "info", "--format", "{{json .}}"])
    if docker_info_raw:
        try:
            dinfo = json.loads(docker_info_raw)
            if isinstance(dinfo.get("MemTotal"), int):
                docker_vm_mem_bytes = dinfo["MemTotal"]
            if isinstance(dinfo.get("NCPU"), int):
                container_cpus = dinfo["NCPU"]
            container_os = dinfo.get("OperatingSystem") or dinfo.get("OSType")
            container_arch = dinfo.get("Architecture")
        except Exception:
            pass

    if in_docker:
        cgroup_raw = _run_cmd(
            ["docker", "exec", container, "sh", "-c", "cat /sys/fs/cgroup/memory.max 2>/dev/null || true"]
        )
        if cgroup_raw:
            container_cgroup_max = cgroup_raw.strip()

    if container_mem_limit_bytes and container_mem_limit_bytes > 0:
        mem_limit_desc = f"{round(container_mem_limit_bytes / (1024**3), 2)} GiB (container limit)"
    elif docker_vm_mem_bytes:
        mem_limit_desc = (
            f"unlimited per-container (Docker VM limit: "
            f"{round(docker_vm_mem_bytes / (1024**3), 2)} GiB / {docker_vm_mem_bytes} bytes)"
        )
    else:
        mem_limit_desc = "unknown"

    return {
        "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "container_os": f"{container_os} ({container_arch})" if container_os else None,
        "cpu": host_cpu,
        "cpu_cores": container_cpus or host_cores,
        "ran_in_docker": in_docker,
        "docker_container": container if in_docker else None,
        "docker_memory_limit": mem_limit_desc,
        "docker_vm_memory_bytes": docker_vm_mem_bytes,
        "container_memory_limit_bytes": container_mem_limit_bytes,
        "container_cgroup_memory_max": container_cgroup_max,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark RoleFit /api/search latency.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--mode", default="rerank", choices=["dense", "lexical", "hybrid", "rerank"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--container", default="rolefit-api-1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    if len(queries) != 15:
        raise RuntimeError(f"Expected 15 queries in {QUERIES_PATH}, got {len(queries)}")

    client_times_ms: list[float] = []
    server_times_ms: list[float] = []

    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        health = client.get("/health")
        health.raise_for_status()

        total_rounds = args.warmup_rounds + args.rounds
        for r_idx in range(total_rounds):
            is_warmup = r_idx < args.warmup_rounds
            label = f"warmup {r_idx + 1}/{args.warmup_rounds}" if is_warmup else f"round {r_idx - args.warmup_rounds + 1}/{args.rounds}"
            round_client_ms: list[float] = []
            round_server_ms: list[float] = []

            for q in queries:
                payload = {"q": q["text"], "mode": args.mode, "top_k": args.top_k}
                t0 = time.perf_counter()
                resp = client.post("/api/search", json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    print(
                        f"Request failed ({label}, query={q['id']}): HTTP {resp.status_code} {resp.text}",
                        file=sys.stderr,
                    )
                    return 1
                data = resp.json()
                srv_ms = float(data["took_ms"])
                round_client_ms.append(elapsed_ms)
                round_server_ms.append(srv_ms)

                if not is_warmup:
                    client_times_ms.append(elapsed_ms)
                    server_times_ms.append(srv_ms)

            print(
                f"[{label}] {len(queries)} queries: "
                f"client p50={percentile(round_client_ms, 50):.2f}ms, "
                f"server p50={percentile(round_server_ms, 50):.2f}ms"
                + (" (discarded)" if is_warmup else "")
            )

    result = {
        "endpoint": "/api/search",
        "mode": args.mode,
        "top_k": args.top_k,
        "queries_per_round": len(queries),
        "warmup_rounds": args.warmup_rounds,
        "warmup_requests": args.warmup_rounds * len(queries),
        "measured_rounds": args.rounds,
        "measured_requests": len(client_times_ms),
        "total_requests": (args.warmup_rounds + args.rounds) * len(queries),
        "client_ms": summarize(client_times_ms),
        "server_ms": summarize(server_times_ms),
        "hardware": collect_hardware(args.container),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n=== Benchmark Summary ===")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
