from agents.heuristic_agent import HeuristicAgent
from agents.mcts_agent import MCTSAgent
from core.game import CaroGame


def encode_board(board, player):
    opponent = 3 - player
    return [
        1.0 if cell == player else -1.0 if cell == opponent else 0.0
        for row in board
        for cell in row
    ]


def generate_teacher_dataset(games=100, board_size=9, seed=0):
    """Collect state-to-move examples from HeuristicAgent self-play."""
    features = []
    labels = []

    for game_index in range(games):
        game = CaroGame(board_size)
        teacher = HeuristicAgent(seed=seed + game_index)
        while not game.game_over:
            move = teacher.choose_move(game)
            if move is None:
                break
            row, col = move
            features.append(encode_board(game.board, game.current_player))
            labels.append(row * board_size + col)
            if not game.make_move(row, col):
                raise RuntimeError(f"Teacher returned an illegal move: {move}")

    return features, labels


def make_policy_value_fn(model, board_size):
    import torch

    def evaluate(board, player):
        features = encode_board(board, player)
        inputs = torch.tensor([features], dtype=torch.float32)
        with torch.inference_mode():
            logits, value = model(inputs)
        return logits[0].tolist(), float(value[0].item())

    return evaluate


def generate_self_play_dataset(
    games=10,
    board_size=9,
    seed=0,
    iterations=40,
    rollout_depth=8,
    candidate_limit=7,
    model=None,
):
    """Collect board, MCTS policy, and final-result targets from self-play."""
    import random

    import torch

    from training.model import CaroPolicyNet

    torch.manual_seed(seed)
    policy_model = model or CaroPolicyNet(board_size=board_size)
    policy_model.eval()
    policy_value_fn = make_policy_value_fn(policy_model, board_size)
    rng = random.Random(seed)
    features = []
    policies = []
    values = []

    for game_index in range(games):
        game = CaroGame(board_size)
        search = MCTSAgent(
            iterations=iterations,
            rollout_depth=rollout_depth,
            candidate_limit=candidate_limit,
            seed=seed + game_index,
            policy_value_fn=policy_value_fn,
        )
        episode = []
        while not game.game_over:
            player = game.current_player
            policy = search.search(game, temperature=1.0)
            if not policy:
                break
            target = [0.0] * (board_size * board_size)
            moves, weights = zip(*policy.items())
            for (row, col), weight in policy.items():
                target[row * board_size + col] = weight
            move = rng.choices(moves, weights=weights, k=1)[0]
            episode.append((encode_board(game.board, player), target, player))
            if not game.make_move(*move):
                raise RuntimeError(f"MCTS returned an illegal move: {move}")

        for encoded, target, player in episode:
            outcome = 0.0 if game.winner == 0 else (1.0 if game.winner == player else -1.0)
            features.append(encoded)
            policies.append(target)
            values.append(outcome)

    return features, policies, values
