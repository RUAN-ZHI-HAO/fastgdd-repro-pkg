"""Classify explicit allocator errors without importing GPU dependencies."""
def failure_kind(exc):
    message = str(exc).lower()
    if "cuda out of memory" in message or "cuda error: out of memory" in message:
        return "cuda_oom"
    if isinstance(exc, MemoryError) or (
        "defaultcpuallocator" in message and
        any(x in message for x in ("can't allocate", "cannot allocate", "not enough memory"))
    ):
        return "cpu_oom"
    return "other"
