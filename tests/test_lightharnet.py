import pytest
import torch

from whar_models import WHARModelID, build_model


def test_matches_published_parameter_count() -> None:
    model = build_model(WHARModelID.LIGHTHARNET, input_channels=9, window_length=128, num_classes=6)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 31_658


@pytest.mark.parametrize(("channels", "timesteps", "classes"), [(3, 150, 6), (12, 101, 8)])
def test_trains_on_alternate_sensor_layouts(channels: int, timesteps: int, classes: int) -> None:
    model = build_model(
        WHARModelID.LIGHTHARNET, input_channels=channels, window_length=timesteps, num_classes=classes
    )
    logits = model(torch.randn(2, channels, timesteps))
    assert logits.shape == (2, classes)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, classes - 1]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_rejects_window_shorter_than_pooling_kernel() -> None:
    with pytest.raises(ValueError, match="at least two timesteps"):
        build_model(WHARModelID.LIGHTHARNET, input_channels=3, window_length=1, num_classes=6)
