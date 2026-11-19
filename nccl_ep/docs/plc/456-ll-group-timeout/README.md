# Runtime LL group wait timeouts (MR !456)

## Problem and requirements

TRT-LLM changes MoE communication timeout budgets between warmup, graph capture,
and serving. Its source build currently patches NCCL EP to add a group timeout
setter and getter. Group creation alone cannot express those phase changes
without rebuilding communicators' EP resources and handles.

Provide the same C symbols and Python methods upstream, without adding fields to
public structs or changing device code, kernel arguments, or resource lifetime.
Preserve main's sub-millisecond precision, saturating arithmetic, and existing
creation-time environment precedence. This proposal controls the existing LL
wait budget; it does not promise a wall-clock deadline for an entire operation.

## Proposed API and behavior

```c
ncclResult_t ncclEpGroupSetTimeout(ncclEpGroup_t group, uint64_t timeout_ns);
ncclResult_t ncclEpGroupGetTimeout(ncclEpGroup_t group, uint64_t* timeout_ns);
```

Python exposes `Group.set_timeout_ns(timeout_ns)` and `Group.get_timeout_ns()`.
Both are local host operations, with no allocation, device calls, stream work,
or synchronization. They work with masking enabled or disabled. HT groups
return `ncclInvalidUsage`: HT waits do not consume the group's LL cycle budget.
NULL inputs return `ncclInvalidArgument`; an unavailable recorded clock rate
returns `ncclInternalError`.

A positive setter value overrides the current budget, including an environment
setting. Zero restores the exact cycle budget resolved at group creation:
positive `NCCL_EP_TIMEOUT_MS`, otherwise nonzero `config.timeout_ns`, otherwise
the compile-time default. Reset never re-reads the environment and never means
an infinite or zero-cycle timeout. Timeout changes neither clear error flags nor
re-admit masked ranks.

Creation and updates share conversion code in `nccl_ep.cc`. Nanoseconds convert
to cycles using the recorded device clock rate, split at the millisecond boundary
to avoid multiplication overflow. Positive setter values round down, clamp to at
least one cycle, and saturate at `UINT64_MAX / 2`. The getter reports the active
cycle budget rounded up to nanoseconds, saturating at `UINT64_MAX`. It reports
the effective value, which may differ from the request. GPU clock variation
makes this a nominal duration, as with the existing creation-time timeout.

Only two private group fields are added: the creation-time cycle budget and the
clock rate used for conversion. Public struct sizes, initializers, and ABI
ledgers are unchanged. Bindings are regenerated from the header and cybind config.

## Launches, concurrency, and CUDA graphs

Existing LL dispatch, combine, and mask-clean launch paths already copy the
budget into their kernel parameters. The setter changes future launches only;
in-flight work and graph nodes already captured retain their budget on replay.
No device synchronization is needed because the mutable setting is host state.
Callers serialize setters, getters, launches/capture, and destruction for one
group. A setter is not a collective, though applications should choose compatible
budgets across participating ranks to avoid premature timeout on one rank.

```python
group.set_timeout_ns(1_800_000_000_000)  # Warmup budget.
warmup()
group.set_timeout_ns(100_000_000_000)    # Budget to snapshot into serving graph.
# Capture dispatch/combine here. Every replay keeps the captured budget.
group.set_timeout_ns(0)                # Restore eager-launch defaults only.
```

Applications needing a different timeout for an existing graph must recapture
or explicitly update its kernel parameters outside this API. This setter does
not make graph replay consult mutable host state.

## Alternatives considered

| Design | Benefits | Costs and decision |
| --- | --- | --- |
| Mutable host group budget (proposed) | Matches existing launch plumbing and TRT-LLM API; no device work, public struct fields, or extra kernel parameters | Caller serialization; graph snapshots are explicit. Smallest change for phase-based budgets. |
| Per-operation config field | Explicit launch-local policy; different callers can choose independent budgets | Extends multiple public dispatch/combine config structs and ABI ledgers, plus Python config surfaces; mask-clean needs a separate policy. Prefer if independent concurrent launch budgets become a requirement. |
| Device-resident mutable budget | Can change existing graphs without recapture | Adds device loads and lifetime/ordering rules; must define whether a running wait observes a change and avoid cross-stream races. Changes capture semantics and adds overhead. Not needed for the current contract. |
| Recreate the group with a new config | Uses existing API and immutable settings | Collective resource setup, handle rebuilding, and graph lifetime complications at each phase transition. Too disruptive for a timeout update. |
| Re-read an environment variable on launch | No new public API | Process-global policy and environment access on a hot path; difficult concurrency and surprising capture behavior. Keep environment resolution at creation. |
| Only expose a setter | Slightly smaller surface | Cannot inspect effective quantization or saturation; diverges from the downstream API. Keep the getter for diagnostics. |

## Compatibility and scope

Names and reset/capture semantics match TRT-LLM's downstream patch. Differences
are intentional: sub-ms values are accepted, oversized budgets saturate at main's
safe cap, and HT rejects an ineffective update. Existing callers and creation
precedence remain unchanged. Older native libraries lack the new symbols; the
existing dynamic loader reports FunctionNotFoundError when an API is called.
Upstreaming alone does not remove TRT-LLM's patch: its pinned revision must advance
and its build-time patch entry must then be removed in a separate integration.

## Validation and remaining checks

Existing lifecycle coverage is extended for NULL inputs, sub-ms and one-ns
requests, large values, reset to the creation budget, and HT rejection. Existing
Python API coverage checks method forwarding and invalid-group handling.

Before merge, run lifecycle tests on SM90+ with at least two ranks. Add or execute
an LL fault-injection scenario to verify a stalled peer expires using the selected
budget, with and without masking. Capture at budget A, change to B, and verify
replay still uses A while a new eager launch uses B. Check reset for default,
config, and environment-selected creation budgets and verify one group's changes
do not affect another. These GPU behavior checks are not claimed by local
compile-only validation.
