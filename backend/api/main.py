from fastapi import FastAPI

app = FastAPI(
    title="offside-reconstruction",
    version="0.1.0",
    description="Backend for the offside reconstruction pipeline.",
)


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    """Liveness probe.

    Returns ``{"status": "ok"}`` with HTTP 200 whenever the process is
    serving requests. Intended for container/orchestrator health checks
    and smoke tests, not for deep dependency checks (DB, model load,
    etc.) which belong on a separate ``/ready`` endpoint later.
    """
    return {"status": "ok"}
