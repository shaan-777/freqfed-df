"""Federated aggregation and simulation utilities."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import torch
from torch import nn


State = dict[str, torch.Tensor]


def average_states(states: list[State], weights: list[int | float]) -> State:
    if not states:
        raise ValueError("Cannot average an empty state list.")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("State weights must sum to a positive value.")

    averaged: State = {}
    for key in states[0]:
        value = None
        for state, weight in zip(states, weights):
            contribution = state[key].float() * (float(weight) / total)
            value = contribution if value is None else value + contribution
        averaged[key] = value.to(dtype=states[0][key].dtype)
    return averaged


def fedavg(client_states: list[State], client_weights: list[int | float]) -> State:
    return average_states(client_states, client_weights)


def frequency_aware_average(
    current_state: State,
    client_states: list[State],
    client_weights: list[int | float],
    client_families: list[str],
) -> State:
    """Aggregate shared layers globally and frequency experts by client family."""
    if not (len(client_states) == len(client_weights) == len(client_families)):
        raise ValueError("client_states, client_weights, and client_families must align.")

    grouped_states: dict[str, list[State]] = defaultdict(list)
    grouped_weights: dict[str, list[int | float]] = defaultdict(list)
    for state, weight, family in zip(client_states, client_weights, client_families):
        grouped_states[family].append(state)
        grouped_weights[family].append(weight)
        if family == "mixed":
            grouped_states["gan"].append(state)
            grouped_weights["gan"].append(weight)
            grouped_states["diffusion"].append(state)
            grouped_weights["diffusion"].append(weight)

    global_avg = average_states(client_states, client_weights)
    gan_avg = (
        average_states(grouped_states["gan"], grouped_weights["gan"])
        if grouped_states["gan"]
        else current_state
    )
    diffusion_avg = (
        average_states(grouped_states["diffusion"], grouped_weights["diffusion"])
        if grouped_states["diffusion"]
        else current_state
    )

    new_state: State = {}
    for key in current_state:
        if key.startswith("gan_expert"):
            new_state[key] = gan_avg[key]
        elif key.startswith("diffusion_expert"):
            new_state[key] = diffusion_avg[key]
        else:
            new_state[key] = global_avg[key]
    return new_state


def model_update_size_mb(model: nn.Module) -> float:
    bytes_total = 0
    for tensor in model.state_dict().values():
        bytes_total += tensor.numel() * tensor.element_size()
    return bytes_total / (1024 * 1024)


def clone_model(model: nn.Module) -> nn.Module:
    return deepcopy(model)

