"""Composable WAM programs and real-time chunk execution (zero dependencies)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    ComposedWAM,
    FunctionActionExpert,
    FunctionFuturePredictor,
    FunctionWAMModel,
    RealtimePolicy,
    TemporalEnsembler,
    WAMProgram,
)


def future(observation, *, denoise_steps=None, previous=None, **kwargs):
    return {
        "frame": "refined" if previous else "coarse",
        "denoise_steps": denoise_steps,
        "latents": [1.0, 0.5],
    }


def action(observation, *, future=None, latents=None, **kwargs):
    return [[0.8, 0.2] if future is not None else [1.0, 0.0]]


def main() -> None:
    model = ComposedWAM(
        FunctionFuturePredictor(future),
        FunctionActionExpert(action),
        progressive_steps=(2, 4),
    )
    print("WAM programs:")
    for program in WAMProgram.ALL:
        prediction = model.predict({"image": [[0]]}, program=program)
        print(f"  {program:<18} actions={prediction.actions} future={prediction.future}")

    print("Overlapping chunks with temporal ensembling:")
    ensembler = TemporalEnsembler(decay=0.5)
    ensembler.add([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    ensembler.add([[1.0, 1.0], [1.0, 1.0]])
    while ensembler:
        print("  action:", ensembler.next())

    policy = RealtimePolicy(
        FunctionWAMModel(lambda obs, **kwargs: [[1.0, 1.0], [1.0, 1.0]]),
        prefetch=False,
    )
    try:
        print("RealtimePolicy action:", policy.act({"image": [[0]]}))
    finally:
        policy.close()


if __name__ == "__main__":
    main()
