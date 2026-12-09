"""Command line entry points."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from nyc_eta import config
from nyc_eta.experiments import run_experiment

app = typer.Typer(help="NYC taxi ETA retraining platform and serving API.")


@app.command()
def run(
    work_dir: Path = typer.Option(Path("work"), help="Working directory."),
    smoke: bool = typer.Option(False, help="Smoke mode: 3 months, small samples."),
) -> None:
    """Run the frozen protocol (train/val/deploy months)."""
    manifest = run_experiment(work_dir, smoke=smoke)
    typer.echo(
        json.dumps(
            {
                "ordering_ok": manifest["ordering_ok"],
                "total_s": manifest["total_s"],
                "git_sha": manifest["git_sha"],
            },
            indent=2,
        )
    )


@app.command()
def serve(
    bundle: Path = typer.Option(
        Path("results/model_bundle"), envvar=["NYC_ETA_MODEL_DIR", "NYC_ETA_BUNDLE"]
    ),
    web_dist: Path = typer.Option(Path("web/dist"), envvar="NYC_ETA_WEB"),
    host: str = "0.0.0.0",
    port: int = 8000,
) -> None:
    """Serve the FastAPI + Prometheus prediction API and built website."""
    import uvicorn

    from nyc_eta.service import create_app

    uvicorn.run(create_app(bundle, web_dist), host=host, port=port)


@app.command()
def bench(
    bundle: Path = typer.Option(
        Path("results/model_bundle"), envvar=["NYC_ETA_MODEL_DIR", "NYC_ETA_BUNDLE"]
    ),
    out: Path = typer.Option(Path("results/serving_http_bench.json")),
    n_requests: int = 300,
    warmup: int = 20,
    concurrency: int = 10,
) -> None:
    """Benchmark a live uvicorn HTTP server over TCP and scrape /metrics."""
    from nyc_eta.serving.http_bench import run_http_benchmark

    res = run_http_benchmark(
        bundle,
        out_path=out,
        n_requests=n_requests,
        warmup_requests=warmup,
        concurrency=concurrency,
    )
    typer.echo(json.dumps(res, indent=2))


@app.command()
def months() -> None:
    """Print the frozen month split."""
    typer.echo(
        json.dumps(
            {
                "train": config.TRAIN_MONTHS,
                "validation": config.VALIDATION_MONTHS,
                "deploy_first": config.DEPLOY_MONTHS[0],
                "deploy_last": config.DEPLOY_MONTHS[-1],
                "served_train": config.SERVED_TRAIN_MONTHS,
                "smoke": config.SMOKE_MONTHS,
            },
            indent=2,
        )
    )
