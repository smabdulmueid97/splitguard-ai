"""FastAPI wrapper around the SplitGuard engine."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core import analyse, load_rows

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"

app = FastAPI(title="SplitGuard AI", version="1.0.0")


class Row(BaseModel):
    text: str
    label: str | None = None


class CheckRequest(BaseModel):
    train: list[Row]
    test: list[Row]
    threshold: float = Field(default=0.8, ge=0.0, le=1.0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "network_calls": 0, "stored_rows": 0}


@app.get("/api/demo")
def demo() -> dict:
    train = load_rows((ROOT / "examples" / "train.csv").read_text(), "train.csv")
    test = load_rows((ROOT / "examples" / "test.csv").read_text(), "test.csv")
    return {"train": train, "test": test, "report": analyse(train, test)}


@app.post("/api/check")
def check(request: CheckRequest) -> dict:
    train = [row.model_dump() for row in request.train]
    test = [row.model_dump() for row in request.test]
    return analyse(train, test, threshold=request.threshold)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
