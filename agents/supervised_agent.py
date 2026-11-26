from pathlib import Path

from agents.heuristic_agent import HeuristicAgent


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "checkpoints"
    / "caro_policy.pt"
)


def _load_torch():
    try:
        import torch
        from training.model import CaroPolicyNet
    except (ImportError, OSError):
        return None, None
    return torch, CaroPolicyNet


class SupervisedAgent:
    """Policy-network agent; uses the teacher policy until a model is trained."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, seed=None):
        self.checkpoint = Path(checkpoint)
        self.teacher = HeuristicAgent(seed=seed)
        self.torch, self.model_class = _load_torch()
        self.is_available = self.torch is not None
        self.model = None
        self.board_size = None
        self.last_policy = {}
        self.is_trained = False
        self._load_checkpoint()

    def _load_checkpoint(self):
        if not self.is_available or not self.checkpoint.is_file():
            return

        try:
            payload = self.torch.load(
                self.checkpoint,
                map_location="cpu",
                weights_only=True,
            )
            board_size = int(payload.get("board_size", 9))
            if board_size < 1:
                return
            model = self.model_class(board_size=board_size)
            model.load_state_dict(payload["model_state_dict"], strict=False)
            model.eval()
        except (OSError, KeyError, RuntimeError, TypeError, ValueError):
            return

        self.model = model
        self.board_size = board_size
        self.is_trained = True

    def policy_distribution(self, game):
        self.last_policy = {}
        if self.model is None or game.size != self.board_size:
            return self.last_policy

        from training.dataset import encode_board

        features = encode_board(game.board, game.current_player)
        board_tensor = self.torch.tensor([features], dtype=self.torch.float32)
        with self.torch.inference_mode():
            output = self.model(board_tensor)
            logits = output[0][0] if isinstance(output, tuple) else output[0]
        legal = game.legal_actions()
        indices = [row * game.size + col for row, col in legal]
        if not indices:
            return self.last_policy
        probabilities = self.torch.softmax(logits[indices], dim=0).tolist()
        self.last_policy = {
            move: probability for move, probability in zip(legal, probabilities)
        }
        return self.last_policy

    def choose_move(self, game):
        self.last_policy = {}
        if not game.legal_actions():
            return None
        if self.model is None or not self.is_available or game.size != self.board_size:
            return self.teacher.choose_move(game)
        policy = self.policy_distribution(game)
        return max(policy, key=policy.get) if policy else None
