#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run on an idle, dedicated Accel-P guest with no other fdinfo readers."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

PARAM = Path("/sys/module/accelp/parameters")
CTL = os.environ.get("ACCELPCTL", "accelpctl")


def counter(name):
    return int((PARAM / name).read_text())


def sample(proc):
    assert proc.poll() is None, "inference process exited early"
    clients = {}
    for fd in Path(f"/proc/{proc.pid}/fd").iterdir():
        try:
            if not os.readlink(fd).startswith("/dev/accel/accel"):
                continue
            lines = (fd.parent.parent / "fdinfo" / fd.name).read_text().splitlines()
        except FileNotFoundError:
            continue
        fields = dict(line.split(":", 1) for line in lines if ":" in line)
        assert not any(k.startswith("drm-engine-") for k in fields)
        if "accelp-npu-time" in fields:
            ns, unit = fields["accelp-npu-time"].split()
            assert unit == "ns" and int(ns) % 100 == 0
            clients[fields["drm-client-id"]] = (int(ns), int(fields["accelp-npu-inferences"]))
    assert len(clients) == 1, "expected one timed OpenVINO client"
    return next(iter(clients.items()))


def measure(proc):
    line = subprocess.check_output([CTL, "npu", str(proc.pid)], text=True, timeout=5)
    print(line.strip(), flush=True)
    fields = dict(pair.split("=") for pair in line.split())
    assert int(fields["PID"]) == proc.pid
    assert int(fields["elapsed_ns"]) >= 1_000_000_000
    return float(fields["NPU"].rstrip("%"))


def main():
    assert not counter("npu_clients"), "requires an idle NPU"
    names = ("npu_stats_queries", "npu_stats_errors", "npu_errors", "npu_inferences")
    queries, errors, failed, jobs = map(counter, names)
    children = []
    count = 3500
    try:
        workload = Path(__file__).with_name("shared_io.py")
        for seed in (27, 28):
            cmd = [sys.executable, "-B", str(workload), "--count", str(count), "--seed", str(seed)]
            children.append(subprocess.Popen(cmd))
        a, b = children
        deadline = time.monotonic() + 20
        while counter("npu_clients") < 2 or counter("npu_inferences") < jobs + 250:
            assert time.monotonic() < deadline and all(p.poll() is None for p in children)
            time.sleep(.05)
        assert counter("npu_stats_queries") == queries, "unsolicited statistics queries"
        owner, first = sample(a)
        assert sample(a) == (owner, first)
        assert counter("npu_stats_queries") == queries + 1
        other, second = sample(b)
        assert owner != other
        a.send_signal(signal.SIGSTOP)
        time.sleep(.3)
        paused = sample(a)
        assert measure(a) == 0 and sample(a) == paused
        assert sample(b)[1][0] > second[0]
        a.send_signal(signal.SIGCONT)
        assert 0 < measure(a) <= 100
        resumed = sample(a)
        assert resumed[0] == owner and resumed[1][0] > paused[1][0]
        assert resumed[1][1] > paused[1][1]
        for proc in children:
            assert proc.wait(timeout=60) == 0
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    assert counter("npu_stats_errors") == errors and counter("npu_errors") == failed
    assert counter("npu_inferences") == jobs + count * 2
    assert counter("npu_clients") == counter("npu_bytes") == 0
    print("PASS: on-demand queries, cache, isolation, pause/resume and cleanup")


if __name__ == "__main__":
    main()
