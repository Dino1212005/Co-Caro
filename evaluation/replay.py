def replay_board(match, board_size=None, ply=None):
    """Rebuild a match board after zero or more trace moves."""
    trace = match.get("trace")
    if trace is None:
        raise ValueError("Match does not contain a move trace")
    size = board_size or match.get("board_size")
    if not isinstance(size, int) or size < 1:
        raise ValueError("A positive board_size is required")
    if ply is not None and ply < 0:
        raise ValueError("ply must be non-negative")

    moves = trace if ply is None else trace[:ply]
    board = [[0] * size for _ in range(size)]
    for entry in moves:
        row, col = entry["move"]
        player = entry["player"]
        if player not in (1, 2) or not (0 <= row < size and 0 <= col < size):
            raise ValueError("Trace contains an invalid move")
        if board[row][col] != 0:
            raise ValueError("Trace places more than one piece in a cell")
        board[row][col] = player
    return board