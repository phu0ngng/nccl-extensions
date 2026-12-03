#!/usr/bin/env python3

"""Verify the readiness-signal bindings against the nccl_ep.h struct ABI."""

from __future__ import annotations

import re
from pathlib import Path

import nccl.ep as ep
from nccl._extensions.bindings import nccl_ep as low_level


HEADER = Path(__file__).resolve().parents[2] / "nccl_ep" / "include" / "nccl_ep.h"
# (macro prefix, generated dtype, generated class, facade class)
STRUCTS = (
    ("NCCL_EP_SIGNAL", low_level.signal_dtype, low_level.Signal, ep.Signal),
    (
        "NCCL_EP_DISPATCH_OUTPUTS",
        low_level.dispatch_outputs_dtype,
        low_level.DispatchOutputs,
        ep.DispatchOutputs,
    ),
    (
        "NCCL_EP_COMBINE_INPUTS",
        low_level.combine_inputs_dtype,
        low_level.CombineInputs,
        ep.CombineInputs,
    ),
)


def header_macros() -> dict[str, str]:
    text = HEADER.read_text(encoding="utf-8").replace("\\\n", " ")
    return dict(re.findall(r"^#define\s+(NCCL_EP_\w+)\s+(.+?)\s*$", text, re.MULTILINE))


def check(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def check_struct(macros: dict[str, str], prefix: str, dtype, low_cls, facade_cls) -> None:
    magic = int(macros["NCCL_EP_MAGIC"].rstrip("uU"), 0)
    current = int(macros[f"{prefix}_CURRENT_VERSION"])
    for version in range(1, current + 1):
        size = int(macros[f"{prefix}_V{version}_SIZE"].rstrip("uU"))
        last = macros[f"{prefix}_V{version}_LAST_FIELD"]
        field_dtype, offset = dtype.fields[last][:2]
        check(
            offset + field_dtype.itemsize == size,
            f"{prefix} V{version}: {last} ends at {offset + field_dtype.itemsize}, header size {size}",
        )
        if version == current:
            check(dtype.itemsize == size, f"{prefix}: binding size {dtype.itemsize}, header V{version} {size}")

    # The init macro: size of the current version, NCCL_EP_MAGIC, every other field zero.
    init = re.fullmatch(r"NCCL_EP_STRUCT_INIT\((\w+), NCCL_EP_MAGIC\)", macros[f"{prefix}_INIT"])
    check(init is not None, f"{prefix}_INIT is {macros[prefix + '_INIT']!r}")
    for obj in (low_cls(), facade_cls()._lowpp):
        check(obj.size_ == dtype.itemsize, f"{prefix}: init size {obj.size_}")
        check(obj.magic == magic, f"{prefix}: init magic {obj.magic:#x}")
        for name in dtype.names:
            if name not in ("size_", "magic"):
                check(int(getattr(obj, name)) == 0, f"{prefix}: init {name} is {getattr(obj, name)}")


def main() -> None:
    macros = header_macros()
    for prefix, dtype, low_cls, facade_cls in STRUCTS:
        check_struct(macros, prefix, dtype, low_cls, facade_cls)

    # ep.SIGNAL_TILE_FULL is NCCL_EP_SIGNAL_TILE_FULL, and each tile dimension defaults to it.
    full = int(macros["NCCL_EP_SIGNAL_TILE_FULL"])
    check(
        ep.SIGNAL_TILE_FULL == full,
        f"ep.SIGNAL_TILE_FULL is {ep.SIGNAL_TILE_FULL}, NCCL_EP_SIGNAL_TILE_FULL is {full}",
    )
    default = ep.Signal()
    check(
        default.tile_rows == full and default.tile_cols == full,
        f"ep.Signal defaults to ({default.tile_rows}, {default.tile_cols}), NCCL_EP_SIGNAL_TILE_FULL is {full}",
    )

    # The facade passes a nested Signal to the C pointer fields by address.
    signal = ep.Signal(tile_cols=1024)
    check(
        ep.DispatchOutputs(dispatch_signal=signal)._lowpp.dispatch_signal == signal._lowpp.ptr,
        "DispatchOutputs.dispatch_signal does not hold the Signal address",
    )
    check(
        ep.CombineInputs(combine_signal=signal)._lowpp.combine_signal == signal._lowpp.ptr,
        "CombineInputs.combine_signal does not hold the Signal address",
    )

    print("Signal Python bindings: PASSED")


if __name__ == "__main__":
    main()
