"""Inspect the archived state dictionary without constructing an assumed forward pass."""

import io
from pathlib import Path
from zipfile import ZipFile

import torch


def load_checkpoint():
    """Read the study state dictionary on CPU so it can be used on either device."""
    path = Path(__file__).resolve().parents[1] / "data/data_st_gcn.zip"
    with ZipFile(path) as archive:
        weights = io.BytesIO(archive.read("data_st_gcn/model/model_v10.pth"))
    return torch.load(weights, map_location="cpu", weights_only=True)


def main():
    state = load_checkpoint()
    adjacency = state["A"]
    assert adjacency.shape == (1, 16, 16)
    support = (adjacency > 0).to(adjacency.dtype)
    assert torch.all(support.diagonal(dim1=-2, dim2=-1) == 1)
    torch.testing.assert_close(adjacency, support / support.sum(dim=1, keepdim=True))
    assert not torch.allclose(adjacency, adjacency.transpose(1, 2))
    for layer, inputs in enumerate([3, 64, 64, 64]):
        prefix = f"st_gcn_networks.{layer}."
        assert state[prefix + "gcn.conv.weight"].shape == (64, inputs, 1, 1)
        assert state[prefix + "tcn.1.weight"].shape == (64, 64, 9, 1)
        assert state[f"edge_importance.{layer}"].shape == adjacency.shape
    assert state["fc.weight"].shape == (1, 64, 1, 1)
    print("Four 64-channel graph blocks, temporal kernel 9, column-normalised 16-node graph, 64-to-1 head.")
    print("State dictionary entries:", len(state))
    print("Input batch-normalisation update count:", int(state["data_bn.num_batches_tracked"]))


if __name__ == "__main__":
    main()
