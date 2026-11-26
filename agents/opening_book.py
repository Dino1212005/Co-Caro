def opening_book_move(board):
    """Return a small size-independent center opening, or None outside it."""
    size = len(board)
    occupied = [
        (row, col)
        for row in range(size)
        for col in range(size)
        if board[row][col]
    ]
    center = (size // 2, size // 2)
    if not occupied:
        return center
    if len(occupied) != 1 or occupied[0] != center:
        return None

    row, col = center
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for row_offset, col_offset in offsets:
        move = row + row_offset, col + col_offset
        if 0 <= move[0] < size and 0 <= move[1] < size and board[move[0]][move[1]] == 0:
            return move
    return None