"""Teaching new cities: the new head learns them, and the 28 old outputs don't move."""

import pytest
import torch
from torch import nn

from geowarlock import custom
from geowarlock.cities import CITIES
from geowarlock.models import DINOV2_DIM, classification_head

N_OLD = len(CITIES)


def _base_head():
    torch.manual_seed(0)
    head = classification_head(DINOV2_DIM, N_OLD)
    return {k: v.detach().clone() for k, v in head.state_dict().items()}


def _cluster(center, n, generator):
    return center + 0.3 * torch.randn(n, DINOV2_DIM, generator=generator)


@pytest.fixture(scope="module")
def trained():
    g = torch.Generator().manual_seed(1)
    centers = torch.randn(N_OLD + 2, DINOV2_DIM, generator=g) * 2
    bank_x = torch.cat([_cluster(centers[i], 20, g) for i in range(N_OLD)])
    bank_y = torch.arange(N_OLD).repeat_interleave(20)
    photos = {
        "amman": [_cluster(centers[N_OLD], 10, g) for _ in range(10)],
        "nairobi": [_cluster(centers[N_OLD + 1], 10, g) for _ in range(10)],
    }
    base = _base_head()
    head_state, holdout = custom.train_new_cities(base, (bank_x, bank_y), photos)
    return base, head_state, holdout, centers


def test_new_cities_are_learned(trained):
    _, _, holdout, _ = trained
    assert holdout == {"amman": [2, 2], "nairobi": [2, 2]}


def test_old_outputs_are_unchanged(trained):
    base, head_state, _, _ = trained
    assert torch.equal(head_state["0.weight"], base["0.weight"])
    assert torch.equal(head_state["3.weight"][:N_OLD], base["3.weight"])
    assert torch.equal(head_state["3.bias"][:N_OLD], base["3.bias"])
    assert head_state["3.weight"].shape[0] == N_OLD + 2


def test_known_city_is_refused():
    for name in ["Tokyo", "São Paulo", "Copenhagen", "londres"]:
        with pytest.raises(ValueError):
            custom.check_new_city(custom.slug(name), name)
    custom.check_new_city("porto-alegre", "Porto Alegre")  # not one of the 28: fine


class _Backbone(nn.Module):
    """Stands in for DINOv2: any image batch -> 768 features."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, DINOV2_DIM)

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3)))


def test_save_and_load_roundtrip(trained, tmp_path):
    _, head_state, holdout, _ = trained
    new = {"amman": {"name": "Amman", "lat": 31.95, "lon": 35.93},
           "nairobi": {"name": "Nairobi", "lat": None, "lon": None}}
    path = custom.save_custom("Amman + Nairobi", new, head_state, holdout, tmp_path)
    assert path.name == "amman-nairobi.pth"
    model, info = custom.load_custom(path, _Backbone())
    assert info["key"] == "custom-amman-nairobi"
    assert info["classes"] == CITIES + ["amman", "nairobi"]
    assert info["new_cities"]["nairobi"]["lat"] is None
    assert model(torch.rand(2, 3, 224, 224)).shape == (2, N_OLD + 2)
    assert custom.list_custom(tmp_path) == [path]


def test_pretty_name_and_mean_location():
    assert custom.pretty_name("porto-alegre") == "Porto Alegre"
    assert custom.pretty_name("new_york") == "New York"
    assert custom.mean_location([(1.0, 2.0), (3.0, 4.0)]) == (2.0, 3.0)
    assert custom.mean_location([]) is None
