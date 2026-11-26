import tempfile
import unittest
from pathlib import Path

import torch

from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from agents.supervised_agent import SupervisedAgent
from core.game import CaroGame
from evaluation.statistics import latency_summary, wilson_interval
from evaluation.replay import replay_board
from evaluation.tournament import run_tournament
from training.dataset import generate_self_play_dataset
from training.model import CaroPolicyNet


class LearningEvaluationTests(unittest.TestCase):
    def test_policy_value_network_and_mcts_targets(self):
        model = CaroPolicyNet(board_size=11)
        logits, value = model(torch.zeros((2, 121)))
        self.assertEqual(tuple(logits.shape), (2, 121))
        self.assertEqual(tuple(value.shape), (2,))
        self.assertTrue(torch.all(value >= -1).item())
        self.assertTrue(torch.all(value <= 1).item())

        game = CaroGame(11)
        game.make_move(5, 5)
        game.make_move(4, 4)
        evaluator = lambda board, player: ([0.0] * 121, 0.1)
        policy = MCTSAgent(
            iterations=5,
            candidate_limit=4,
            seed=2,
            policy_value_fn=evaluator,
        ).search(game)
        self.assertAlmostEqual(sum(policy.values()), 1.0)
        self.assertTrue(all(game.board[row][col] == 0 for row, col in policy))

    def test_self_play_creates_policy_and_outcome_targets(self):
        features, policies, values = generate_self_play_dataset(
            games=1,
            board_size=3,
            seed=4,
            iterations=2,
            candidate_limit=3,
        )
        self.assertTrue(features)
        self.assertEqual(len(features), len(policies))
        self.assertEqual(len(features), len(values))
        self.assertTrue(all(abs(sum(policy) - 1.0) < 1e-6 for policy in policies))
        self.assertTrue(all(value in (-1.0, 0.0, 1.0) for value in values))

    def test_tournament_records_trace_latency_matrix_elo_and_heatmap(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_tournament(
                board_size=3,
                seed=11,
                seed_count=2,
                agent_factories={
                    "First": lambda seed: RandomAgent(seed),
                    "Second": lambda seed: RandomAgent(seed),
                },
                results_path=Path(folder) / "results.json",
            )

        self.assertEqual(len(result["matches"]), 2)
        first_snapshot = replay_board(result["matches"][0], ply=1)
        self.assertEqual(sum(cell != 0 for row in first_snapshot for cell in row), 1)
        self.assertNotIn("board", result["matches"][0]["trace"][0])
        self.assertIn("p95_ms", result["latency"]["First"])
        self.assertIn("win_rate_ci95", result["standings"]["First"])
        self.assertIn("Second", result["matrix"]["First"])
        self.assertIn("First", result["elo"])
        self.assertEqual(len(result["policy_heatmaps"]["First"]), 3)

    def test_statistics_return_finite_intervals_and_percentiles(self):
        low, high = wilson_interval(5, 10)
        latency = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)
        self.assertEqual(latency["p50_ms"], 3.0)
        self.assertGreater(latency["p95_ms"], latency["p50_ms"])

    def test_supervised_checkpoint_supports_larger_board(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            model = CaroPolicyNet(board_size=11)
            torch.save({"board_size": 11, "model_state_dict": model.state_dict()}, path)
            agent = SupervisedAgent(checkpoint=path)
            move = agent.choose_move(CaroGame(11))
        self.assertTrue(agent.is_trained)
        self.assertIn(move, CaroGame(11).legal_actions())


if __name__ == "__main__":
    unittest.main()
