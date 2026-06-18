#!/usr/bin/env python
"""Run a Colab-friendly sequential federated experiment."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from freqfed_df.data import make_loader
from freqfed_df.federated import fedavg, frequency_aware_average, model_update_size_mb
from freqfed_df.models import FreqFedDetector, trainable_parameter_count
from freqfed_df.splits import client_family, read_manifest
from freqfed_df.train import device_from_arg, evaluate, train_one_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--aggregation", choices=["fedavg", "freqaware"], default="freqaware")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--backbone", choices=["simple", "mobilenet_v3_small", "efficientnet_b0"], default="simple")
    parser.add_argument("--no-frequency", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    rows = read_manifest(args.manifest)
    train_rows_by_client = defaultdict(list)
    eval_rows = []
    for row in rows:
        if row.split == "train" and row.client_id != "server_eval":
            train_rows_by_client[row.client_id].append(row)
        elif row.split in {"val", "test"}:
            eval_rows.append(row)

    if not train_rows_by_client:
        raise RuntimeError("No training clients found in manifest.")
    if not eval_rows:
        raise RuntimeError("No validation/test rows found in manifest.")

    model = FreqFedDetector(backbone=args.backbone, use_frequency=not args.no_frequency)
    print(f"Device: {device}")
    print(f"Trainable parameters: {trainable_parameter_count(model):,}")
    print(f"Model update size: {model_update_size_mb(model):.2f} MB")

    eval_loader = make_loader(
        eval_rows,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    history = []
    for round_idx in range(1, args.rounds + 1):
        client_states = []
        client_weights = []
        client_families = []
        current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        for client_id, client_rows in sorted(train_rows_by_client.items()):
            family = client_family(client_id)
            local_model = FreqFedDetector(backbone=args.backbone, use_frequency=not args.no_frequency)
            local_model.load_state_dict(current_state)
            loader = make_loader(
                client_rows,
                image_size=args.image_size,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
            )
            state, samples = train_one_client(
                local_model,
                loader,
                family=family,
                epochs=args.local_epochs,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                device=device,
            )
            client_states.append(state)
            client_weights.append(samples)
            client_families.append(family)

        if args.aggregation == "fedavg":
            new_state = fedavg(client_states, client_weights)
        else:
            new_state = frequency_aware_average(current_state, client_states, client_weights, client_families)
        model.load_state_dict(new_state)

        metrics = evaluate(model, eval_loader, device=device)
        record = {"round": round_idx, **metrics}
        history.append(record)
        print(json.dumps(record, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(history, indent=2))
    print(f"Wrote metrics to {args.output}")


if __name__ == "__main__":
    main()

