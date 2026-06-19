# """Dataset manifest and client split helpers."""

# from __future__ import annotations

# import csv
# import random
# from collections import defaultdict
# from dataclasses import dataclass
# from pathlib import Path


# IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# FAMILIES = {"real", "gan", "diffusion"}


# @dataclass(frozen=True)
# class ManifestRow:
#     path: str
#     label: int
#     family: str
#     method: str
#     split: str
#     client_id: str


# def discover_images(root: Path) -> list[dict[str, str | int]]:
#     """Discover images under root/family/method/image."""
#     rows: list[dict[str, str | int]] = []
#     for family_dir in sorted(root.iterdir()):
#         if not family_dir.is_dir():
#             continue
#         family = family_dir.name.lower()
#         if family not in FAMILIES:
#             continue
#         label = 0 if family == "real" else 1
#         for method_dir in sorted(family_dir.iterdir()):
#             if not method_dir.is_dir():
#                 continue
#             for path in sorted(method_dir.rglob("*")):
#                 if path.suffix.lower() in IMAGE_EXTENSIONS:
#                     rows.append(
#                         {
#                             "path": str(path),
#                             "label": label,
#                             "family": family,
#                             "method": method_dir.name,
#                         }
#                     )
#     return rows


# def assign_splits(
#     rows: list[dict[str, str | int]],
#     seed: int = 7,
#     train_ratio: float = 0.7,
#     val_ratio: float = 0.15,
# ) -> list[dict[str, str | int]]:
#     """Assign train/val/test splits within each family/method group."""
#     rng = random.Random(seed)
#     grouped: dict[tuple[str, str], list[dict[str, str | int]]] = defaultdict(list)
#     for row in rows:
#         grouped[(str(row["family"]), str(row["method"]))].append(row)

#     out: list[dict[str, str | int]] = []
#     for group_rows in grouped.values():
#         shuffled = list(group_rows)
#         rng.shuffle(shuffled)
#         n = len(shuffled)
#         train_cut = int(n * train_ratio)
#         val_cut = int(n * (train_ratio + val_ratio))
#         for i, row in enumerate(shuffled):
#             row = dict(row)
#             if i < train_cut:
#                 row["split"] = "train"
#             elif i < val_cut:
#                 row["split"] = "val"
#             else:
#                 row["split"] = "test"
#             out.append(row)
#     return out


# def assign_clients(
#     rows: list[dict[str, str | int]],
#     strategy: str = "family_skew",
#     seed: int = 7,
#     num_iid_clients: int = 3,
#     mixed_fraction: float = 0.2,
# ) -> list[dict[str, str | int]]:
#     """Assign client IDs for simulated federated experiments."""
#     rng = random.Random(seed)
#     out: list[dict[str, str | int]] = []
#     for row in rows:
#         row = dict(row)
#         family = str(row["family"])
#         if row.get("split") != "train":
#             row["client_id"] = "server_eval"
#         elif strategy == "iid":
#             row["client_id"] = f"client_{rng.randrange(num_iid_clients)}"
#         elif strategy == "family_skew":
#             if family == "gan":
#                 row["client_id"] = "client_mixed" if rng.random() < mixed_fraction else "client_gan"
#             elif family == "diffusion":
#                 row["client_id"] = "client_mixed" if rng.random() < mixed_fraction else "client_diffusion"
#             else:
#                 row["client_id"] = rng.choice(["client_gan", "client_diffusion", "client_mixed"])
#         elif strategy == "method_skew":
#     if family == "real":
#         row["client_id"] = rng.choice([
#             "client_gan_Deepfakes",
#             "client_gan_Face2Face",
#             "client_gan_FaceSwap",
#             "client_gan_NeuralTextures",
#         ])
#     else:
#         row["client_id"] = f"client_{family}_{row['method']}"
#         else:
#             raise ValueError(f"Unknown split strategy: {strategy}")
#         out.append(row)
#     return out


# def write_manifest(rows: list[dict[str, str | int]], output: Path) -> None:
#     output.parent.mkdir(parents=True, exist_ok=True)
#     fieldnames = ["path", "label", "family", "method", "split", "client_id"]
#     with output.open("w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=fieldnames)
#         writer.writeheader()
#         for row in rows:
#             writer.writerow({key: row[key] for key in fieldnames})


# def read_manifest(path: Path) -> list[ManifestRow]:
#     with path.open(newline="") as f:
#         reader = csv.DictReader(f)
#         rows = []
#         for row in reader:
#             rows.append(
#                 ManifestRow(
#                     path=row["path"],
#                     label=int(row["label"]),
#                     family=row["family"],
#                     method=row["method"],
#                     split=row["split"],
#                     client_id=row["client_id"],
#                 )
#             )
#     return rows


# def client_family(client_id: str) -> str:
#     lower = client_id.lower()
#     if "diffusion" in lower:
#         return "diffusion"
#     if "gan" in lower:
#         return "gan"
#     return "mixed"
"""Dataset manifest and client split helpers."""


from __future__ import annotations


import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path



IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FAMILIES = {"real", "gan", "diffusion"}



@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: int
    family: str
    method: str
    split: str
    client_id: str



def discover_images(root: Path) -> list[dict[str, str | int]]:
    """Discover images under root/family/method/image."""
    rows: list[dict[str, str | int]] = []
    for family_dir in sorted(root.iterdir()):
        if not family_dir.is_dir():
            continue
        family = family_dir.name.lower()
        if family not in FAMILIES:
            continue
        label = 0 if family == "real" else 1
        for method_dir in sorted(family_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            for path in sorted(method_dir.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append(
                        {
                            "path": str(path),
                            "label": label,
                            "family": family,
                            "method": method_dir.name,
                        }
                    )
    return rows



def assign_splits(
    rows: list[dict[str, str | int]],
    seed: int = 7,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> list[dict[str, str | int]]:
    """Assign train/val/test splits within each family/method group."""
    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[dict[str, str | int]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["family"]), str(row["method"]))].append(row)


    out: list[dict[str, str | int]] = []
    for group_rows in grouped.values():
        shuffled = list(group_rows)
        rng.shuffle(shuffled)
        n = len(shuffled)
        train_cut = int(n * train_ratio)
        val_cut = int(n * (train_ratio + val_ratio))
        for i, row in enumerate(shuffled):
            row = dict(row)
            if i < train_cut:
                row["split"] = "train"
            elif i < val_cut:
                row["split"] = "val"
            else:
                row["split"] = "test"
            out.append(row)
    return out



def assign_clients(
    rows: list[dict[str, str | int]],
    strategy: str = "family_skew",
    seed: int = 7,
    num_iid_clients: int = 3,
    mixed_fraction: float = 0.2,
) -> list[dict[str, str | int]]:
    """Assign client IDs for simulated federated experiments."""
    rng = random.Random(seed)
    out: list[dict[str, str | int]] = []
    for row in rows:
        row = dict(row)
        family = str(row["family"])
        if row.get("split") != "train":
            row["client_id"] = "server_eval"
        elif strategy == "iid":
            row["client_id"] = f"client_{rng.randrange(num_iid_clients)}"
        elif strategy == "family_skew":
            if family == "gan":
                row["client_id"] = "client_mixed" if rng.random() < mixed_fraction else "client_gan"
            elif family == "diffusion":
                row["client_id"] = "client_mixed" if rng.random() < mixed_fraction else "client_diffusion"
            else:
                row["client_id"] = rng.choice(["client_gan", "client_diffusion", "client_mixed"])
        elif strategy == "method_skew":
            if family == "real":
                row["client_id"] = rng.choice([
                    "client_gan_Deepfakes",
                    "client_gan_Face2Face",
                    "client_gan_FaceSwap",
                    "client_gan_NeuralTextures",
                ])
            else:
                row["client_id"] = f"client_{family}_{row['method']}"
        else:
            raise ValueError(f"Unknown split strategy: {strategy}")
        out.append(row)
    return out



def write_manifest(rows: list[dict[str, str | int]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "label", "family", "method", "split", "client_id"]
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})



def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            rows.append(
                ManifestRow(
                    path=row["path"],
                    label=int(row["label"]),
                    family=row["family"],
                    method=row["method"],
                    split=row["split"],
                    client_id=row["client_id"],
                )
            )
    return rows



def client_family(client_id: str) -> str:
    lower = client_id.lower()
    if "diffusion" in lower:
        return "diffusion"
    if "gan" in lower:
        return "gan"
    return "mixed"