import argparse
import json
from datetime import datetime
from pathlib import Path

from agents.heuristic_agent import HeuristicAgent
from agents.mcts_agent import MCTSAgent
from agents.minimax_agent import MinimaxAgent
from evaluation.tournament import run_tournament


def run_ablation(
    seed_count=100,
    board_size=9,
    seed=0,
    depth_values=(1, 2, 3),
    iteration_values=(25, 50, 100),
    rollout_depth_values=(6, 12, 18),
    candidate_limit_values=(5, 7, 9),
    output="evaluation/results/ablation.json",
):
    experiments = []
    sweeps = (
        ("depth", depth_values),
        ("iterations", iteration_values),
        ("rollout_depth", rollout_depth_values),
        ("candidate_limit", candidate_limit_values),
    )
    for parameter, values in sweeps:
        for value in values:
            settings = {
                "depth": 2,
                "iterations": 50,
                "rollout_depth": 12,
                "candidate_limit": 7,
            }
            settings[parameter] = value
            search_name = f"{parameter}={value}"
            if parameter == "depth":
                search_factory = lambda game_seed, depth=value: MinimaxAgent(depth=depth)
            else:
                search_factory = lambda game_seed, config=settings: MCTSAgent(
                    iterations=config["iterations"],
                    rollout_depth=config["rollout_depth"],
                    candidate_limit=config["candidate_limit"],
                    seed=game_seed,
                )
            result = run_tournament(
                board_size=board_size,
                seed=seed,
                seed_count=seed_count,
                agent_factories={
                    search_name: search_factory,
                    "Heuristic": lambda game_seed: HeuristicAgent(seed=game_seed),
                },
                results_path=None,
                include_trace=False,
            )
            experiments.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "settings": settings,
                    "search_agent": search_name,
                    "standings": result["standings"],
                    "elo": result["elo"],
                    "latency": result["latency"],
                    "matrix": result["matrix"],
                    "seeds": [match["seed"] for match in result["matches"]],
                }
            )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "board_size": board_size,
        "seed_count_per_experiment": seed_count,
        "seed_base": seed,
        "method": "one-factor-at-a-time",
        "experiments": experiments,
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_values(value):
    return tuple(int(item) for item in value.split(",") if item)


def main():
    parser = argparse.ArgumentParser(description="Run one-factor-at-a-time search ablations")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth", type=_parse_values, default=(1, 2, 3))
    parser.add_argument("--iterations", type=_parse_values, default=(25, 50, 100))
    parser.add_argument("--rollout-depth", type=_parse_values, default=(6, 12, 18))
    parser.add_argument("--candidate-limit", type=_parse_values, default=(5, 7, 9))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/ablation.json"))
    args = parser.parse_args()
    payload = run_ablation(
        seed_count=args.seeds,
        board_size=args.board_size,
        seed=args.seed,
        depth_values=args.depth,
        iteration_values=args.iterations,
        rollout_depth_values=args.rollout_depth,
        candidate_limit_values=args.candidate_limit,
        output=args.output,
    )
    print(f"Saved {len(payload['experiments'])} experiments to {args.output}")


if __name__ == "__main__":
    main()