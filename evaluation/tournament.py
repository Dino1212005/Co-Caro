import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from agents.heuristic_agent import HeuristicAgent
from agents.mcts_agent import MCTSAgent
from agents.minimax_agent import MinimaxAgent
from agents.random_agent import RandomAgent
from agents.supervised_agent import SupervisedAgent
from core.game import CaroGame
from evaluation.statistics import (
    create_standings,
    elo_ratings,
    latency_summary,
    rank_standings,
    record_result,
    wilson_interval,
)


RESULTS_PATH = Path(__file__).resolve().parent / "results" / "latest_tournament.json"


def default_agent_factories():
    supervised = SupervisedAgent()
    supervised_name = "Supervised" if supervised.is_trained else "Supervised (teacher fallback)"
    return {
        "Random": lambda seed: RandomAgent(seed=seed),
        "Heuristic": lambda seed: HeuristicAgent(seed=seed),
        "Minimax": lambda seed: MinimaxAgent(depth=2, candidate_limit=5),
        "MCTS": lambda seed: MCTSAgent(
            iterations=30,
            rollout_depth=8,
            candidate_limit=5,
            seed=seed,
        ),
        supervised_name: lambda seed: SupervisedAgent(seed=seed),
    }


def run_tournament(
    games_per_pair=2,
    board_size=9,
    seed=0,
    agent_factories=None,
    results_path=RESULTS_PATH,
    seed_count=None,
    include_trace=True,
    include_board_snapshots=False,
):
    """Run a round robin, alternate sides, and persist standings and game records."""
    if games_per_pair < 1:
        raise ValueError("games_per_pair must be at least 1")
    pair_games = seed_count if seed_count is not None else games_per_pair
    if pair_games < 1:
        raise ValueError("seed_count must be at least 1")

    factories = agent_factories or default_agent_factories()
    names = list(factories)
    standings = create_standings(names)
    matches = []
    matrix = {
        first: {second: {"played": 0, "wins": 0, "draws": 0, "losses": 0} for second in names if second != first}
        for first in names
    }
    latencies = {name: [] for name in names}
    heatmaps = {name: [[0.0] * board_size for _ in range(board_size)] for name in names}
    game_number = 0

    for first_index, first_name in enumerate(names):
        for second_name in names[first_index + 1:]:
            for series_game in range(pair_games):
                game_number += 1
                game_seed = seed + game_number * 10
                first_factory = factories[first_name]
                second_factory = factories[second_name]
                if series_game % 2:
                    player_factories = {1: second_factory, 2: first_factory}
                    player_names = {1: second_name, 2: first_name}
                else:
                    player_factories = {1: first_factory, 2: second_factory}
                    player_names = {1: first_name, 2: second_name}

                game = CaroGame(board_size)
                agents = {
                    player: factory(game_seed + player)
                    for player, factory in player_factories.items()
                }
                illegal_by = None
                trace = []
                while not game.game_over:
                    player = game.current_player
                    agent = agents[player]
                    started = time.perf_counter()
                    move = agent.choose_move(game)
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    agent_name = player_names[player]
                    latencies[agent_name].append(elapsed_ms)
                    policy = getattr(agent, "last_policy", None)
                    if not policy and move is not None:
                        policy = {move: 1.0}
                    sparse_policy = [
                        [row, col, float(probability)]
                        for (row, col), probability in (policy or {}).items()
                    ]
                    if move is None or not game.make_move(*move):
                        illegal_by = player
                        break
                    if include_trace:
                        trace_entry = {
                                "ply": game.moves_count,
                                "player": player,
                                "agent": agent_name,
                                "move": list(move),
                                "latency_ms": round(elapsed_ms, 3),
                                "policy": sparse_policy,
                            }
                        if include_board_snapshots:
                            trace_entry["board"] = [row[:] for row in game.board]
                        trace.append(trace_entry)
                    for row, col, probability in sparse_policy:
                        heatmaps[agent_name][row][col] += probability

                if illegal_by is not None:
                    winner_name = player_names[3 - illegal_by]
                    result = "forfeit"
                elif game.winner in (1, 2):
                    winner_name = player_names[game.winner]
                    result = "win"
                else:
                    winner_name = None
                    result = "draw"

                record_result(
                    standings,
                    winner_name,
                    first_name,
                    second_name,
                )
                matrix[first_name][second_name]["played"] += 1
                matrix[second_name][first_name]["played"] += 1
                if winner_name is None:
                    matrix[first_name][second_name]["draws"] += 1
                    matrix[second_name][first_name]["draws"] += 1
                else:
                    loser_name = second_name if winner_name == first_name else first_name
                    matrix[winner_name][loser_name]["wins"] += 1
                    matrix[loser_name][winner_name]["losses"] += 1
                match_record = {
                    "seed": game_seed,
                    "board_size": board_size,
                        "agent_a": first_name,
                        "agent_b": second_name,
                        "player_x": player_names[1],
                        "player_o": player_names[2],
                        "winner": winner_name,
                        "result": result,
                        "moves": game.moves_count,
                    }
                if include_trace:
                    match_record["trace"] = trace
                matches.append(match_record)

    for stats in standings.values():
        score = stats["wins"] + 0.5 * stats["draws"]
        stats["win_rate"] = score / stats["played"] if stats["played"] else 0.0
        stats["win_rate_ci95"] = wilson_interval(score, stats["played"])

    heatmaps = {
        name: [[round(value, 4) for value in row] for row in grid]
        for name, grid in heatmaps.items()
    }

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "board_size": board_size,
        "games_per_pair": pair_games,
        "seed_count_per_pair": pair_games,
        "seed_base": seed,
        "standings": standings,
        "ranking": [
            {"agent": name, **stats}
            for name, stats in rank_standings(standings)
        ],
        "matrix": matrix,
        "elo": elo_ratings(names, matches),
        "latency": {name: latency_summary(samples) for name, samples in latencies.items()},
        "policy_heatmaps": heatmaps,
        "matches": matches,
    }
    if results_path is not None:
        destination = Path(results_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Run a Caro AI round-robin tournament")
    parser.add_argument("--games-per-pair", type=int, default=2)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--board-snapshots", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    result = run_tournament(
        games_per_pair=args.games_per_pair,
        board_size=args.board_size,
        seed=args.seed,
        results_path=args.output,
        seed_count=args.seeds,
        include_board_snapshots=args.board_snapshots,
    )
    for position, row in enumerate(result["ranking"], start=1):
        print(
            f"{position}. {row['agent']}: {row['points']} points "
            f"({row['wins']}W/{row['draws']}D/{row['losses']}L)"
        )
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
