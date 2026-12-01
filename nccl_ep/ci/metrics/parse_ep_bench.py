"""Repo-owned NCCL EP log parser and nvsubmit metrics protocol v1 command.

Read a benchmark log on stdin; write JSON to stdout and diagnostics to stderr.
Requires only Python 3.10+ and the standard library, with no nvsubmit dependency.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any

MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_NUMBER = r"(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[+-]?(?i:nan|inf(?:inity)?))"

_REPORT_START = "=== NCCL EP Performance Benchmark ==="
_CONFIG_RE = re.compile(r"^\s{2}(?P<key>[^:]+):\s*(?P<value>.+?)\s*$")
_PHASE_RE = re.compile(
    r"^(?P<operation>Dispatch|Combine|Total \(D\+C\)):\s+"
    rf"(?:(?:avg|total|kernel)=(?P<avg>{_NUMBER}) us)"
    rf"(?:,?\s*(?:min=|\(min=)(?P<min>{_NUMBER})(?: us)?"
    rf",\s*max=(?P<max>{_NUMBER})(?: us)?\)?)?"
    r"(?P<tail>.*)$"
)
_PERCENTILES_RE = re.compile(
    rf",\s*p50=(?P<p50>{_NUMBER}) us,\s*"
    rf"p99=(?P<p99>{_NUMBER}) us"
)
_BANDWIDTH_RE = re.compile(
    r"^(?P<kind>bus bandwidth \(excl\. protocol headers\)|algorithm bandwidth):\s+"
    rf"avg=(?P<avg>{_NUMBER}) GB/s,\s*min=(?P<min>{_NUMBER}) GB/s"
    rf"(?: \(rank \d+\))?,\s*max=(?P<max>{_NUMBER}) GB/s"
)
_DIRECTIONAL_BW_RE = re.compile(
    rf"^(?P<direction>recv|send):\s+total_bw=(?P<total>{_NUMBER})\s+"
    rf"nvl_bw=(?P<nvl>{_NUMBER})\s+(?P<fabric>rdma|scale_out)_bw=(?P<external>{_NUMBER}) GB/s$"
)
_NAMED_KERNEL_RE = re.compile(
    r"^(?P<name>DispatchEpilogue|CombinePrologue|CombineEpilogue):\s+"
    rf"kernel=(?P<value>{_NUMBER}) us$"
)
_UNFUSED_SYNC_RE = re.compile(
    rf"^UnfusedSync:\s+head=(?P<head>{_NUMBER}) us\s+"
    rf"tail=(?P<tail>{_NUMBER}) us"
)
_SETUP_RE = re.compile(
    r"^(?P<name>ncclEpCreateGroup|Handle creation):\s+"
    rf"avg=(?P<avg>{_NUMBER}) ms,\s*min=(?P<min>{_NUMBER}) ms,\s*"
    rf"max=(?P<max>{_NUMBER}) ms$"
)
_MEMORY_RE = re.compile(
    r"^(?P<name>Total device memory|Used pre-create|Used post-combine|EP-induced delta):\s+"
    rf"(?P<value>{_NUMBER}) MB$"
)
_PAYLOAD_RE = re.compile(
    rf"^Mean payload/rank:\s+dispatch=(?P<dispatch_mb>{_NUMBER}) MB "
    rf"\((?P<dispatch_messages>{_NUMBER}) messages\),\s*"
    rf"combine=(?P<combine_mb>{_NUMBER}) MB "
    rf"\((?P<combine_messages>{_NUMBER}) messages\),\s*"
    rf"valid selections=(?P<valid_selections>{_NUMBER})$"
)
_HT_PAYLOAD_RE = re.compile(
    rf"^Logical payload bytes .*:\s+total_send=(?P<total_send_mb>{_NUMBER}) MB "
    rf"\((?P<total_send_tokens>\d+) tokens\),\s*rdma_send=(?P<rdma_send_mb>{_NUMBER}) MB "
    rf"\((?P<rdma_send_tokens>\d+) tokens\),\s*rdma_recv=(?P<rdma_recv_mb>{_NUMBER}) MB "
    rf"\((?P<rdma_recv_tokens>\d+) tokens\),\s*total_recv=(?P<total_recv_mb>{_NUMBER}) MB "
    r"\((?P<total_recv_tokens>\d+) tokens\)$"
)
_EFFECTIVE_PAYLOAD_RE = re.compile(
    r"^Effective bus payload bytes, dispatch leg .*:\s*(?P<counters>.+)$"
)
_PAYLOAD_COUNTER_RE = re.compile(
    r"(?P<name>total_send|nvl_send|scale_out_send|total_recv|nvl_recv|scale_out_recv)="
    rf"(?P<mb>{_NUMBER}) MB \((?P<tokens>\d+) tokens\)"
)
_UPDATE_RE = re.compile(
    rf"^Update:\s+(?P<name>kernel|scan_flat)=(?P<value>{_NUMBER}) us$"
)
_VALIDATION_RE = re.compile(
    r"^Global validation:\s+Dispatch=(?P<dispatch>PASSED|FAILED)"
    r"(?:,\s*Combine=(?P<combine>PASSED|FAILED))?$"
)


@dataclass(frozen=True)
class EpMetric:
    """One named numeric measurement from an EP benchmark report."""

    name: str
    value: float
    unit: str


@dataclass(frozen=True)
class EpReport:
    """Configuration and measurements for one ``ep_bench`` invocation."""

    configuration: dict[str, Any]
    metrics: tuple[EpMetric, ...]


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _config_value(key: str, value: str) -> Any:
    if key in {"ranks", "tokens", "hidden", "top_k", "warmup_iters", "benchmark_iters"}:
        return int(value)
    if key == "experts":
        match = re.fullmatch(r"(\d+) \(local: (\d+)\)", value)
        if match:
            return {"total": int(match.group(1)), "local": int(match.group(2))}
    if key == "max_num_sms" and value.isdigit():
        return int(value)
    if key in {"profile_mode", "validate_mode", "dynamic_tokens", "cupti", "use_zero_copy"}:
        return value.startswith("enabled")
    if key == "algorithm":
        return value.lower()
    return value


def parse_nccl_ep_log(log_content: str | None) -> tuple[EpReport, ...]:
    """Return every NCCL EP performance report found in a mixed scheduler log."""
    if not log_content:
        return ()

    reports: list[EpReport] = []
    configuration: dict[str, Any] | None = None
    metrics: list[EpMetric] = []
    section = ""
    operation = ""
    backward = False

    def add(name: str, value: str | float, unit: str) -> None:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Non-finite metric: {name}")
        metrics.append(EpMetric(("backward." if backward else "") + name, number, unit))

    def finish() -> None:
        nonlocal configuration, metrics
        if configuration is not None and metrics:
            reports.append(EpReport(dict(configuration), tuple(metrics)))
        configuration = None
        metrics = []

    for raw_line in log_content.splitlines():
        line = raw_line.strip()
        if line == _REPORT_START:
            finish()
            configuration = {}
            section = "configuration"
            operation = ""
            backward = False
            continue
        if configuration is None:
            continue

        if line == "================= BACKWARD PASS (High Throughput) =================":
            backward = True
            section = operation = ""
            continue
        if line.startswith("Global backward validation:"):
            status = line.removeprefix("Global backward validation:").strip()
            if status not in {"PASSED", "FAILED"}:
                raise ValueError("Malformed backward validation result")
            metrics.append(EpMetric("validation.backward.passed", float(status == "PASSED"), "1"))
            continue

        if line.startswith("--- Host-observed performance") or line == "--- BW based on total time ---":
            section = "host"
            operation = ""
            continue
        if line.startswith("--- Kernel-only performance") or line == "--- BW based on kernel time ---":
            section = "kernel"
            operation = ""
            continue
        if line == "--- UpdateHandle timing ---":
            backward = False  # UpdateHandle timing belongs to forward routing state.
            section = "update"
            continue
        if line.startswith("=== Setup Timing"):
            section = "setup"
            continue
        if line.startswith("=== GPU Memory"):
            section = "memory"
            continue

        if section == "configuration":
            match = _CONFIG_RE.match(raw_line)
            if match:
                key = _key(match.group("key"))
                configuration[key] = _config_value(key, match.group("value"))
                continue

        match = _PHASE_RE.match(line)
        if match and section in {"host", "kernel"}:
            operation = {"Total (D+C)": "total"}.get(match.group("operation"), match.group("operation").lower())
            add(f"{section}.{operation}.latency.avg", match.group("avg"), "us")
            if match.group("min") is not None:
                add(f"{section}.{operation}.latency.min", match.group("min"), "us")
                add(f"{section}.{operation}.latency.max", match.group("max"), "us")
            if match.group("tail").strip():
                percentiles = _PERCENTILES_RE.fullmatch(match.group("tail").strip())
                if percentiles is None:
                    raise ValueError(f"Malformed latency summary: {line}")
                for statistic in ("p50", "p99"):
                    add(f"{section}.{operation}.latency.{statistic}", percentiles.group(statistic), "us")
            continue

        match = _BANDWIDTH_RE.match(line)
        if match and section in {"host", "kernel"} and operation:
            kind = "bus_bandwidth" if match.group("kind").startswith("bus") else "algorithm_bandwidth"
            for statistic in ("avg", "min", "max"):
                add(f"{section}.{operation}.{kind}.{statistic}", match.group(statistic), "GB/s")
            continue

        match = _DIRECTIONAL_BW_RE.match(line)
        if match and section in {"host", "kernel"} and operation:
            for fabric, value in (
                ("total", match.group("total")), ("nvl", match.group("nvl")),
                (match.group("fabric"), match.group("external")),
            ):
                add(f"{section}.{operation}.{match.group('direction')}.{fabric}_bandwidth", value, "GB/s")
            continue

        match = _NAMED_KERNEL_RE.match(line)
        if match:
            kernel_name = {
                "DispatchEpilogue": "dispatch_epilogue",
                "CombinePrologue": "combine_prologue",
                "CombineEpilogue": "combine_epilogue",
            }[match.group("name")]
            add(f"kernel.{kernel_name}.latency", match.group("value"), "us")
            continue
        match = _UNFUSED_SYNC_RE.match(line)
        if match:
            add("kernel.unfused_sync.head", match.group("head"), "us")
            add("kernel.unfused_sync.tail", match.group("tail"), "us")
            continue
        match = _PAYLOAD_RE.match(line)
        if match:
            add("payload.dispatch.bytes", float(match.group("dispatch_mb")) * 1e6, "bytes")
            add("payload.dispatch.messages", match.group("dispatch_messages"), "messages")
            add("payload.combine.bytes", float(match.group("combine_mb")) * 1e6, "bytes")
            add("payload.combine.messages", match.group("combine_messages"), "messages")
            add("payload.valid_selections", match.group("valid_selections"), "selections")
            continue
        match = _HT_PAYLOAD_RE.match(line)
        if match:
            for name in ("total_send", "rdma_send", "rdma_recv", "total_recv"):
                add(f"payload.{name}.bytes", float(match.group(f"{name}_mb")) * 1e6, "bytes")
                add(f"payload.{name}.tokens", match.group(f"{name}_tokens"), "tokens")
            continue
        match = _EFFECTIVE_PAYLOAD_RE.fullmatch(line)
        if match:
            counters = match.group("counters").split(", ")
            expected = {"total_send", "nvl_send", "scale_out_send", "total_recv", "nvl_recv", "scale_out_recv"}
            parsed = [_PAYLOAD_COUNTER_RE.fullmatch(counter) for counter in counters]
            if (len(parsed) != len(expected) or any(counter is None for counter in parsed)
                    or {counter.group("name") for counter in parsed} != expected):
                raise ValueError("Malformed effective dispatch payload summary")
            for counter in parsed:
                name = counter.group("name")
                add(f"payload.dispatch.{name}.bytes", float(counter.group("mb")) * 1e6, "bytes")
                add(f"payload.dispatch.{name}.tokens", counter.group("tokens"), "tokens")
            continue
        match = _SETUP_RE.match(line)
        if match:
            name = "group_creation" if match.group("name") == "ncclEpCreateGroup" else "handle_creation"
            for statistic in ("avg", "min", "max"):
                add(f"setup.{name}.{statistic}", match.group(statistic), "ms")
            continue
        match = _MEMORY_RE.match(line)
        if match:
            add(f"memory.{_key(match.group('name'))}", match.group("value"), "MB")
            continue
        match = _UPDATE_RE.match(line)
        if match:
            add(f"update.{match.group('name')}", match.group("value"), "us")
            continue
        match = _VALIDATION_RE.match(line)
        if match:
            configuration["validation_dispatch_passed"] = match.group("dispatch") == "PASSED"
            if match.group("combine") is not None:
                configuration["validation_combine_passed"] = match.group("combine") == "PASSED"
            continue
        metric_prefixes = (
            "Dispatch:", "Combine:", "Total (D+C):", "recv:", "send:",
            "bus bandwidth", "algorithm bandwidth", "Mean payload/rank:",
            "Logical payload bytes", "Effective bus payload bytes", "Global validation:",
            "DispatchEpilogue:", "CombinePrologue:", "CombineEpilogue:", "UnfusedSync:",
            "ncclEpCreateGroup:", "Handle creation:", "Total device memory:",
            "Used pre-create:", "Used post-combine:", "EP-induced delta:", "Update:",
        )
        if section in {"host", "kernel", "setup", "memory", "update"} and line.startswith(metric_prefixes):
            raise ValueError(f"Unrecognized benchmark measurement: {line}")

    finish()
    return tuple(reports)


def observations_from_log(log_content: str) -> list[dict[str, Any]]:
    """Flatten benchmark reports into the scalar-dimension v1 contract."""
    reports = parse_nccl_ep_log(log_content)
    report_count = sum(line.strip() == _REPORT_START for line in log_content.splitlines())
    if not reports or len(reports) != report_count:
        raise ValueError("Expected complete EP benchmark reports with recognized measurements")
    observations = []
    for index, report in enumerate(reports):
        dimensions = {"report_index": index}
        for key, value in report.configuration.items():
            if key.startswith("validation_"):
                continue
            if key == "experts" and isinstance(value, dict):
                dimensions["experts_total"] = value["total"]
                dimensions["experts_local"] = value["local"]
            else:
                dimensions[key] = value
        for key, value in dimensions.items():
            if (not isinstance(key, str) or not key.strip() or "\0" in key
                    or not isinstance(value, (str, bool, int, float))
                    or (isinstance(value, str) and "\0" in value)
                    or (isinstance(value, (int, float)) and not math.isfinite(value))):
                raise ValueError(f"Invalid scalar dimension: {key!r}")
        validation_metrics = [
            EpMetric(f"validation.{key[len('validation_'):-len('_passed')]}.passed", float(value), "1")
            for key, value in report.configuration.items()
            if key.startswith("validation_") and key.endswith("_passed")
        ]
        seen = set()
        for metric in (*report.metrics, *validation_metrics):
            if not math.isfinite(metric.value):
                raise ValueError(f"Non-finite metric: {metric.name}")
            if (metric.name, metric.unit) in seen:
                raise ValueError(f"Duplicate metric in report {index}: {metric.name}")
            seen.add((metric.name, metric.unit))
            observations.append({
                "name": metric.name, "value": metric.value,
                "unit": metric.unit, "dimensions": dict(dimensions),
            })
    return observations


def main() -> int:
    try:
        log_content = sys.stdin.buffer.read().decode("utf-8")
        observations = observations_from_log(log_content)
        # Serialize before writing so invalid values never produce partial JSON.
        output = json.dumps({
            "schema_version": 1, "family": "ep_bench", "observations": observations,
        }, allow_nan=False)
        if len(output.encode("utf-8")) + 1 > MAX_OUTPUT_BYTES:
            raise ValueError("Metrics output exceeds the 10 MiB protocol limit")
    except (ValueError, OverflowError) as exc:
        print(f"EP metrics parser: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(output + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
