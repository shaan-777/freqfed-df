from pathlib import Path

from freqfed_df.splits import assign_clients, assign_splits, client_family, discover_images


def test_assign_clients_family_skew_routes_fake_families():
    rows = [
        {"path": "a.jpg", "label": 1, "family": "gan", "method": "m1", "split": "train"},
        {"path": "b.jpg", "label": 1, "family": "diffusion", "method": "m2", "split": "train"},
        {"path": "c.jpg", "label": 0, "family": "real", "method": "orig", "split": "test"},
    ]

    out = assign_clients(rows, strategy="family_skew", seed=7, mixed_fraction=0.0)

    assert out[0]["client_id"] == "client_gan"
    assert out[1]["client_id"] == "client_diffusion"
    assert out[2]["client_id"] == "server_eval"


def test_client_family_parses_client_ids():
    assert client_family("client_gan") == "gan"
    assert client_family("client_diffusion") == "diffusion"
    assert client_family("client_mixed") == "mixed"


def test_discover_images_uses_expected_layout(tmp_path: Path):
    image = tmp_path / "gan" / "FaceSwap" / "sample.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"not a real image")

    rows = discover_images(tmp_path)

    assert rows == [{"path": str(image), "label": 1, "family": "gan", "method": "FaceSwap"}]


def test_assign_splits_preserves_rows():
    rows = [
        {"path": f"{i}.jpg", "label": 1, "family": "gan", "method": "m1"}
        for i in range(10)
    ]

    out = assign_splits(rows, seed=1, train_ratio=0.6, val_ratio=0.2)

    assert len(out) == 10
    assert {row["split"] for row in out} == {"train", "val", "test"}
