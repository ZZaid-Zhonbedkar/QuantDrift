from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO


@dataclass(frozen=True)
class TraceRecord:
    step: int
    tile: int
    tier: str
    ewma: float
    l2: float
    max_abs: float


def read_qlog(source: str | Path | TextIO) -> list[TraceRecord]:
    """Read a version-1 QuantDrift trace into simple immutable records."""
    close = False
    if isinstance(source, (str, Path)):
        source = open(source, encoding="utf-8")
        close = True
    try:
        header = source.readline().strip()
        columns = source.readline().strip()
        if header != "# qdrift-qlog v1" or columns != "step,tile,tier,ewma,l2,max_abs":
            raise ValueError("unsupported or malformed qlog header")
        records: list[TraceRecord] = []
        for line_number, line in enumerate(source, 3):
            fields = line.strip().split(",")
            if len(fields) != 6:
                raise ValueError(f"invalid qlog record on line {line_number}")
            try:
                record = TraceRecord(int(fields[0]), int(fields[1]), fields[2], float(fields[3]), float(fields[4]), float(fields[5]))
            except ValueError as exc:
                raise ValueError(f"invalid qlog values on line {line_number}") from exc
            if record.tier not in {"INT8", "FP32"}:
                raise ValueError(f"invalid precision tier on line {line_number}")
            records.append(record)
        return records
    finally:
        if close:
            source.close()


def write_qlog(records: Iterable[TraceRecord], destination: str | Path | TextIO) -> None:
    """Write records using the stable version-1 QuantDrift trace format."""
    close = False
    if isinstance(destination, (str, Path)):
        destination = open(destination, "w", encoding="utf-8", newline="")
        close = True
    try:
        destination.write("# qdrift-qlog v1\nstep,tile,tier,ewma,l2,max_abs\n")
        for record in records:
            if record.tier not in {"INT8", "FP32"}:
                raise ValueError(f"invalid precision tier: {record.tier}")
            destination.write(f"{record.step},{record.tile},{record.tier},{record.ewma:.9f},{record.l2:.9f},{record.max_abs:.9f}\n")
    finally:
        if close:
            destination.close()


__all__ = ["TraceRecord", "read_qlog", "write_qlog"]
