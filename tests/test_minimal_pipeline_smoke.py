from scripts.run_minimal_pipeline import run_pipeline


def test_minimal_pipeline_smoke():
    assert run_pipeline(verbose=False) == 0
