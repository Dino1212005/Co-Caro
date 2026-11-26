import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from training.dataset import generate_self_play_dataset, generate_teacher_dataset
from training.model import CaroPolicyNet


def _fit(model, inputs, policies, values, epochs, seed):
    dataset = TensorDataset(inputs, policies, values)
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        model.train()
        for batch_inputs, batch_policies, batch_values in loader:
            optimizer.zero_grad()
            logits, value_predictions = model(batch_inputs)
            policy_loss = -(batch_policies * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
            value_loss = torch.nn.functional.mse_loss(value_predictions, batch_values)
            (policy_loss + value_loss).backward()
            optimizer.step()


def _measure(model, inputs, policies, values):
    if not len(inputs):
        return {"policy_loss": None, "value_mse": None, "policy_accuracy": None}
    model.eval()
    with torch.inference_mode():
        logits, value_predictions = model(inputs)
        policy_loss = -(policies * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
        value_mse = torch.nn.functional.mse_loss(value_predictions, values)
        accuracy = (logits.argmax(dim=1) == policies.argmax(dim=1)).float().mean()
    return {
        "policy_loss": float(policy_loss.item()),
        "value_mse": float(value_mse.item()),
        "policy_accuracy": float(accuracy.item()),
    }


def train(
    games=20,
    epochs=8,
    output=None,
    seed=0,
    board_size=9,
    mode="self-play",
    iterations=30,
    rollout_depth=8,
    candidate_limit=7,
    cv_folds=3,
):
    torch.manual_seed(seed)
    if mode == "self-play":
        features, policy_targets, value_targets = generate_self_play_dataset(
            games=games,
            board_size=board_size,
            seed=seed,
            iterations=iterations,
            rollout_depth=rollout_depth,
            candidate_limit=candidate_limit,
        )
    elif mode == "teacher":
        features, labels = generate_teacher_dataset(games=games, board_size=board_size, seed=seed)
        policy_targets = []
        value_targets = [0.0] * len(labels)
        for label in labels:
            target = [0.0] * (board_size * board_size)
            target[label] = 1.0
            policy_targets.append(target)
    else:
        raise ValueError("mode must be 'self-play' or 'teacher'")
    if not policy_targets:
        raise RuntimeError("No training examples were generated")

    inputs = torch.tensor(features, dtype=torch.float32)
    policies = torch.tensor(policy_targets, dtype=torch.float32)
    values = torch.tensor(value_targets, dtype=torch.float32)

    indices = list(range(len(inputs)))
    random.Random(seed).shuffle(indices)
    train_end = max(1, int(len(indices) * 0.8))
    validation_end = max(train_end + 1, int(len(indices) * 0.9))
    train_indices = indices[:train_end]
    validation_indices = indices[train_end:validation_end]
    test_indices = indices[validation_end:]
    if not validation_indices:
        validation_indices = train_indices[-1:]
        train_indices = train_indices[:-1] or train_indices
    train_inputs, train_policies, train_values = inputs[train_indices], policies[train_indices], values[train_indices]
    validation_inputs = inputs[validation_indices]
    validation_policies = policies[validation_indices]
    validation_values = values[validation_indices]

    cross_validation = []
    cv_indices = train_indices[:]
    if cv_folds > 1 and len(cv_indices) >= cv_folds:
        fold_size = len(cv_indices) // cv_folds
        for fold in range(cv_folds):
            start = fold * fold_size
            stop = len(cv_indices) if fold == cv_folds - 1 else start + fold_size
            held_out = cv_indices[start:stop]
            fit_indices = cv_indices[:start] + cv_indices[stop:]
            fold_model = CaroPolicyNet(board_size=board_size)
            _fit(fold_model, inputs[fit_indices], policies[fit_indices], values[fit_indices], epochs, seed + fold)
            metrics = _measure(fold_model, inputs[held_out], policies[held_out], values[held_out])
            cross_validation.append({"fold": fold + 1, **metrics})

    model = CaroPolicyNet(board_size=board_size)
    _fit(model, train_inputs, train_policies, train_values, epochs, seed)
    validation_metrics = _measure(model, validation_inputs, validation_policies, validation_values)
    test_metrics = _measure(model, inputs[test_indices], policies[test_indices], values[test_indices])
    cv_summary = {
        metric: sum(row[metric] for row in cross_validation) / len(cross_validation)
        for metric in ("policy_loss", "value_mse", "policy_accuracy")
    } if cross_validation else {}
    print(f"Train: {len(train_indices)} examples; validation: {validation_metrics}; test: {test_metrics}")
    if cv_summary:
        print(f"{cv_folds}-fold cross-validation: {cv_summary}")

    destination = Path(output) if output else (
        Path(__file__).resolve().parents[1]
        / "models"
        / "checkpoints"
        / "caro_policy.pt"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "board_size": board_size,
            "model_state_dict": model.state_dict(),
            "model_type": "policy_value",
            "mode": mode,
            "training_games": games,
            "training_examples": len(policy_targets),
            "split_sizes": {
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "cross_validation": cross_validation,
            "cross_validation_mean": cv_summary,
        },
        destination,
    )
    print(f"Saved policy-value model to {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description="Train a Caro policy-value model")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--mode", choices=("self-play", "teacher"), default="self-play")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rollout-depth", type=int, default=8)
    parser.add_argument("--candidate-limit", type=int, default=7)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train(
        args.games,
        args.epochs,
        args.output,
        args.seed,
        args.board_size,
        args.mode,
        args.iterations,
        args.rollout_depth,
        args.candidate_limit,
        args.cv_folds,
    )


if __name__ == "__main__":
    main()
