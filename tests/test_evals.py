import json
from pathlib import Path

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import CreateProjectRequest
from app.backend.music_director.quality import validate_direction_outputs


def test_all_golden_scenarios_pass_deterministic_contracts() -> None:
    scenarios = json.loads(Path("evals/golden-scenarios.json").read_text(encoding="utf-8"))
    assert len(scenarios) == 14
    engine = HeuristicMusicEngine()
    for index, raw in enumerate(scenarios, start=1):
        request = CreateProjectRequest.model_validate({key: value for key, value in raw.items() if key != "id"})
        run = engine.direct(f"00000000-0000-0000-0000-{index:012d}", request)
        validate_direction_outputs(request, run.outputs)
        assert run.outputs.arrangement[-1].end_seconds == request.target_duration_seconds
