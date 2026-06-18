import torch

from freqfed_df.federated import fedavg, frequency_aware_average


def test_fedavg_weighted_average():
    states = [
        {"spatial_head.weight": torch.tensor([1.0]), "gan_expert.net.0.weight": torch.tensor([10.0])},
        {"spatial_head.weight": torch.tensor([3.0]), "gan_expert.net.0.weight": torch.tensor([30.0])},
    ]

    out = fedavg(states, [1, 3])

    assert torch.equal(out["spatial_head.weight"], torch.tensor([2.5]))
    assert torch.equal(out["gan_expert.net.0.weight"], torch.tensor([25.0]))


def test_frequency_aware_average_routes_experts_by_family():
    current = {
        "spatial_head.weight": torch.tensor([0.0]),
        "gan_expert.net.0.weight": torch.tensor([0.0]),
        "diffusion_expert.net.0.weight": torch.tensor([0.0]),
    }
    states = [
        {
            "spatial_head.weight": torch.tensor([2.0]),
            "gan_expert.net.0.weight": torch.tensor([10.0]),
            "diffusion_expert.net.0.weight": torch.tensor([100.0]),
        },
        {
            "spatial_head.weight": torch.tensor([4.0]),
            "gan_expert.net.0.weight": torch.tensor([30.0]),
            "diffusion_expert.net.0.weight": torch.tensor([300.0]),
        },
    ]

    out = frequency_aware_average(current, states, [1, 1], ["gan", "diffusion"])

    assert torch.equal(out["spatial_head.weight"], torch.tensor([3.0]))
    assert torch.equal(out["gan_expert.net.0.weight"], torch.tensor([10.0]))
    assert torch.equal(out["diffusion_expert.net.0.weight"], torch.tensor([300.0]))

