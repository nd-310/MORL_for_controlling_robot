from final_eval.final_eval import build_parser, selected_targets
from training.config import ALGORITHMS, ENVIRONMENTS, FINAL_MODEL_SEEDS


def test_final_eval_without_filters_selects_all_27_models():
    args = build_parser().parse_args([])
    targets = selected_targets(args)
    assert len(targets) == 27
    assert set(algorithm for algorithm, _, _ in targets) == set(ALGORITHMS)
    assert set(seed for _, seed, _ in targets) == set(FINAL_MODEL_SEEDS)
    assert set(environment for _, _, environment in targets) == set(ENVIRONMENTS)


def test_final_eval_filters_one_model():
    args = build_parser().parse_args(
        ["--algo", "capql", "--seed", "1", "--env", "mo-halfcheetah-v5"]
    )
    assert selected_targets(args) == [("capql", 1, "mo-halfcheetah-v5")]
