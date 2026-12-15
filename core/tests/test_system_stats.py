"""The on-demand system sample the cloud control plane polls, since RunPod's proxy drops /events."""

from inline_core.studio.system_stats import sample_system


def test_sample_has_host_and_gpu_fields() -> None:
    stats = sample_system()
    assert set(stats) == {"cpu", "ramUsed", "ramTotal", "gpus"}
    assert isinstance(stats["gpus"], list)
    assert stats["ramTotal"] >= stats["ramUsed"] >= 0


def test_sample_reuses_one_sampler() -> None:
    from inline_core.studio import system_stats

    sample_system()
    first = system_stats._sampler
    sample_system()
    assert system_stats._sampler is first
