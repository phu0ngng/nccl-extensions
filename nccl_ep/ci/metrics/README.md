# EP benchmark metrics parser

`parse_ep_bench.py` is maintained with `nccl_ep/ep_bench.cu` and requires only
Python 3.10+ and its standard library. It does not import nvsubmit. Changes to
benchmark log output should update this parser and its fixtures in the same MR.

## Configuration

The root suites reference `../test-types.yml`, whose parser definition is:

```yaml
repo_root: ../..
test_types:
  ep_bench:
    description: NCCL EP benchmarks collecting latency, bandwidth, payload, setup, and memory metrics.
    metrics_parser:
      command: [python3, nccl_ep/ci/metrics/parse_ep_bench.py]
      family: ep_bench
      timeout: 30
```

`repo_root` resolves relative to the registry file, so the parser runs from the
checkout root. The interpreter and script must exist on the **nvsubmit host**,
including when Slurm is remote. Dependencies are not installed on demand.
Commands are argv lists executed without shell expansion. Each declared type
requires a non-empty description; omitting `metrics_parser` disables collection.
`generic` is always available without declaring it and has no parser.

## Invocation and version 1 output contract

nvsubmit invokes this command after a successful test. It supplies the complete
captured log on stdin as UTF-8 and closes stdin at EOF. Failed/skipped tests do not
invoke the parser. The parser must finish within 30 seconds and return zero only
with valid output. It must not daemonize or rely on interactive input. It inherits
the submitting process's environment, not the test's cluster shell setup.

stdout must contain exactly one UTF-8 JSON document, at most 10 MiB (checked after
execution). Diagnostics go to stderr. The envelope has exactly these fields:

```json
{
  "schema_version": 1,
  "family": "ep_bench",
  "observations": [
    {
      "name": "host.dispatch.latency.avg",
      "value": 61.41,
      "unit": "us",
      "dimensions": {
        "report_index": 0,
        "algorithm": "low_latency",
        "tokens": 128,
        "experts_total": 256,
        "experts_local": 32
      }
    }
  ]
}
```

- `schema_version` is the integer `1`; `family` must equal configured `ep_bench`.
- `observations` is a non-empty array. Each observation has exactly `name`,
  `value`, `unit`, and `dimensions`.
- `name` and `unit` are non-empty strings. `value` is a finite JSON number,
  excluding booleans, numeric strings, NaN, and infinities.
- `dimensions` maps non-empty keys to string, boolean, or finite numeric values.
  Nulls, arrays, and nested objects are invalid; `{}` is allowed.
- Strings must be representable as UTF-8 without NUL characters. Unknown fields,
  duplicate JSON keys, and repeated `(name, dimensions, unit)` observations are
  invalid. One invalid observation rejects the whole response.
- Multiple benchmark blocks use distinct, zero-based `report_index` dimensions.
  Configuration fields become dimensions, excluding `validation_*` fields.
  Validation results are preserved as `validation.dispatch.passed` and
  `validation.combine.passed` observations (unit `1`, value `1` for pass or `0`
  for fail), instead of dimensions that would split performance baselines.
- Metric names and units remain compatible with the former EP converter:
  `host.*.latency.*`, `kernel.*.latency.*`, bandwidth in `GB/s`, latency in `us`,
  setup in `ms`, and memory in `MB`. Payload byte counters use decimal MB × 1e6.

The parser rejects report blocks without recognized measurements, malformed
recognized measurements, non-finite values, invalid scalar dimensions, oversized
responses, and duplicate metrics. On error it exits nonzero with a diagnostic on stderr and
no partial JSON. nvsubmit rejects timeouts, missing logs, invalid JSON, family
mismatches, and contract violations too.

Parser failures preserve the functional test result, record `metrics_error`,
produce a JUnit `MetricsParserError`, and make nvsubmit exit nonzero. Other tests
still get parsed, and the failing parser's test is included in the rerun suite.

## Storage and historical comparisons

Repo-parsed observations are stored in `performance_observations` and evaluated
by `../perf-regression.yml` using `benchmark: ep_bench`. The existing latency
metric names and policy thresholds are unchanged. These observations do not
populate the older `ep_reports`/`ep_metrics` tables; dashboards using those tables
must query common observations to include repo-parsed results.

The former parser stored `experts` as a nested `{total, local}` object. The v1
contract requires scalar dimensions, so this parser emits `experts_total` and
`experts_local` instead. **This changes the historical baseline key** for reports
with expert configuration. Those comparisons start with insufficient baseline
until new compatible samples exist; old stored observations remain intact.
Other dimension names and values are retained. Validation flags that previously
lived only in `ep_reports.configuration` are retained as numeric observations,
without becoming comparison dimensions. Keep metric meanings, dimensions, and
units stable; introduce a new metric name or family when meanings change.

## Current and legacy benchmark formats

Fixtures cover both historical and current benchmark log formats. Compatibility
with nvsubmit's former parser is not required. Expert configuration is flattened
into scalar dimensions; validation booleans become the observations above.

The parser also covers output now emitted by `ep_bench.cu`:

- LL `p50`/`p99` latency values become `host.<operation>.latency.p50`/`p99`.
- HT `scale_out_bw` becomes `<section>.<operation>.<send|recv>.scale_out_bandwidth`.
  Legacy `rdma_bw` retains its `.rdma_bandwidth` name. The scale-out and old RDMA
  byte-accounting formats are not silently relabeled as one another.
- The effective dispatch payload summary emits bytes and tokens for all six
  counters under `payload.dispatch.<counter>`, including total, NVLink, and
  scale-out send/receive. The old logical-payload format retains its old names.
- Optional backward-pass metrics use a `backward.` prefix so they cannot collide
  with forward measurements; global backward validation is preserved separately
  as `validation.backward.passed`. UpdateHandle timing keeps its forward names.

LL output does not include a kernel-total latency value, and this parser does not
invent one. HT output includes `kernel.total.latency.avg` when CUPTI timing is
available. Dispatch-only and no-CUPTI runs likewise omit unavailable measurements.
Consequently, policies selecting absent metrics retain the existing
`missing_metric` outcome. The shared regression policy still includes a
kernel-total rule, so this remains a known missing metric for LL runs.

## Local and CI verification

No GPUs, Slurm, nvsubmit installation, or third-party Python dependencies are
needed for the parser tests:

```bash
python3 -m unittest discover -s nccl_ep/ci/metrics -p 'test_*.py'
python3 nccl_ep/ci/metrics/parse_ep_bench.py \
  < nccl_ep/ci/metrics/fixtures/low_latency_log.log
```

Fixtures cover LL and HT timing, bandwidth, payload, setup, and memory output.
Tests cover actual LL/HT availability of policy metrics, both historical and
current bandwidth/payload formats,
percentiles, dispatch-only/no-CUPTI output, backward output, scalar dimensions,
validation flags, multiple reports, malformed/non-finite logs, duplicate metrics,
response size, and the standalone JSON command protocol. The fixtures are
representative source-shaped samples, not recordings of a GPU run. The parent `check:ci-unit` job runs
these tests when EP CI tooling changes.

CI pins nvsubmit to 0.5.0. The migrated suites require the registry/parser
interface and required type descriptions.
