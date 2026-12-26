from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_ARGS = 2


def _load_matrices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            return np.asarray(loaded["left"], dtype=np.float32), np.asarray(loaded["right"], dtype=np.float32)
        except KeyError as exc:
            raise ValueError("NPZ workload must contain `left` and `right` arrays") from exc
        finally:
            loaded.close()
    array = np.asarray(loaded, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 2:
        return array[0], array[1]
    raise ValueError("NPY workload must have shape (2, rows, cols); use NPZ for separate left/right arrays")


def _config(args: argparse.Namespace) -> RuntimeConfig:
    from .runtime import RuntimeConfig
    return RuntimeConfig(tile_size=args.tile_size, epsilon_high=args.eps_high, epsilon_low=args.eps_low, promote_after=args.k_promote, demote_after=args.m_demote)


def _write_session(path: Path, left: np.ndarray, right: np.ndarray, config: RuntimeConfig) -> None:
    import numpy as np
    with path.open("wb") as stream:
        np.savez(stream, left=left, right=right, config=np.array([config.tile_size, config.epsilon_high, config.epsilon_low, config.promote_after, config.demote_after], dtype=np.float64))


def _read_session(path: Path) -> tuple[np.ndarray, np.ndarray, RuntimeConfig]:
    import numpy as np
    from .runtime import RuntimeConfig
    with np.load(path, allow_pickle=False) as session:
        left = np.asarray(session["left"], dtype=np.float32)
        right = np.asarray(session["right"], dtype=np.float32)
        values = session["config"].tolist()
    return left, right, RuntimeConfig(int(values[0]), float(values[1]), float(values[2]), int(values[3]), int(values[4]))


def command_run(args: argparse.Namespace) -> int:
    from .runtime import QuantDriftRuntime
    left, right = _load_matrices(Path(args.input))
    runtime = QuantDriftRuntime(left.shape[0], right.shape[1], _config(args))
    runtime.matmul(left, right)
    runtime.save_trace(args.out)
    if args.session:
        _write_session(Path(args.session), left, right, runtime.config)
    return EXIT_OK


def command_step(args: argparse.Namespace) -> int:
    from .runtime import QuantDriftRuntime
    left, right, config = _read_session(Path(args.session))
    runtime = QuantDriftRuntime(left.shape[0], right.shape[1], config)
    for _ in range(args.steps):
        runtime.matmul(left, right)
    runtime.save_trace(args.trace)
    return EXIT_OK


def command_init(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "qdrift.toml"
    if config.exists() and not args.force:
        raise ValueError(f"{config} already exists; pass --force to replace it")
    config.write_text("""# QuantDrift starter configuration\ntile_size = 64\nepsilon_high = 0.05\nepsilon_low = 0.01\npromote_after = 3\ndemote_after = 10\n""", encoding="utf-8")
    return EXIT_OK


def command_license(_: argparse.Namespace) -> int:
    print("QuantDrift is free software licensed under the GNU GPLv3 or later.")
    print("There is no warranty, to the extent permitted by law.")
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qdrift", description="QuantDrift tiled precision runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="execute one matrix workload")
    run.add_argument("input", help=".npz with left/right arrays or .npy shaped (2, rows, cols)")
    _add_config_args(run)
    run.add_argument("--out", required=True, help="output .qlog path")
    run.add_argument("--session", help="optional .qds session path")
    run.set_defaults(handler=command_run)
    step = subparsers.add_parser("step", help="advance a saved session")
    step.add_argument("session", help=".qds session path")
    step.add_argument("--steps", type=int, default=1)
    step.add_argument("--trace", required=True, help="output .qlog path")
    step.set_defaults(handler=command_step)
    init = subparsers.add_parser("init", help="create starter configuration")
    init.add_argument("directory")
    init.add_argument("--force", action="store_true")
    init.set_defaults(handler=command_init)
    license_parser = subparsers.add_parser("license", help="print license summary")
    license_parser.set_defaults(handler=command_license)
    return parser


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--eps-high", type=float, default=0.05)
    parser.add_argument("--eps-low", type=float, default=0.01)
    parser.add_argument("--k-promote", type=int, default=3)
    parser.add_argument("--m-demote", type=int, default=10)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        if getattr(args, "steps", 1) < 1:
            parser.error("--steps must be positive")
        return args.handler(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"qdrift: {exc}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
