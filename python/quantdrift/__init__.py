__all__ = ["QuantDriftRuntime", "RuntimeConfig", "TraceRecord", "read_qlog", "tiled_matmul", "write_qlog"]


def __getattr__(name):
    if name in {"QuantDriftRuntime", "RuntimeConfig"}:
        from .runtime import QuantDriftRuntime, RuntimeConfig
        return {"QuantDriftRuntime": QuantDriftRuntime, "RuntimeConfig": RuntimeConfig}[name]
    if name == "tiled_matmul":
        from .adapter_numpy import tiled_matmul
        return tiled_matmul
    if name in {"TraceRecord", "read_qlog", "write_qlog"}:
        from .trace import TraceRecord, read_qlog, write_qlog
        return {"TraceRecord": TraceRecord, "read_qlog": read_qlog, "write_qlog": write_qlog}[name]
    raise AttributeError(name)
