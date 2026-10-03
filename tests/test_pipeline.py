import argparse

from training.config import ENVIRONMENTS
from training.train_pipeline import TRAIN_SCRIPTS, build_command, run_pipeline


def test_pipeline_maps_each_algorithm_to_its_train_script():
    args = argparse.Namespace(
        total_timesteps=8_000_000,
        eval_interval=320_000,
        eval_episodes=5,
        max_candidates=50,
        device="auto",
        overwrite=False,
    )
    for algorithm, script in TRAIN_SCRIPTS.items():
        command = build_command(algorithm, 1, ENVIRONMENTS[0], args)
        assert command[1] == str(script)
        assert command[command.index("--seed") + 1] == "1"
        assert command[command.index("--env") + 1] == ENVIRONMENTS[0]


def test_pipeline_continues_after_a_failed_run(monkeypatch):
    calls = []

    class Completed:
        def __init__(self, returncode):
            self.returncode = returncode

    def fake_run(command, **kwargs):
        calls.append(command)
        return Completed(1 if len(calls) == 1 else 0)

    monkeypatch.setattr("training.train_pipeline.subprocess.run", fake_run)
    args = argparse.Namespace(
        algo="capql",
        seeds=[0, 1],
        env=[ENVIRONMENTS[0]],
        total_timesteps=8_000_000,
        eval_interval=320_000,
        eval_episodes=5,
        max_candidates=50,
        device="auto",
        overwrite=False,
    )
    assert run_pipeline(args) == 1
    assert len(calls) == 2
