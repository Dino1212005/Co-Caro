# Bổ sung AI cấp 1 và cấp 2 cho Caro 9x9

## Cấu trúc

```text
Co-Caro/
├── main.py                  # giao diện Pygame
├── core/
│   ├── board.py              # ma trận và thao tác bàn cờ
│   └── game.py               # lượt chơi, luật thắng, kết quả
├── agents/                   # Random, Heuristic, Minimax, MCTS, Supervised
├── training/                 # dataset, policy model, lệnh train
├── evaluation/               # tournament, thống kê, kết quả JSON
├── tests/                    # kiểm thử game và agent
├── data/                     # dữ liệu đầu vào/xử lý
└── models/checkpoints/        # model đã huấn luyện
```


## API mà main.py mong đợi từ game.py

`game.py` cần có lớp `CaroGame` và các thành phần:

- `CaroGame(size=9)`
- `reset()`
- `board`: ma trận, 0 là ô trống, 1 là X, 2 là O
- `current_player`: 1 hoặc 2
- `game_over`: trạng thái kết thúc
- `winning_cells`: danh sách tọa độ thắng (có thể để trống nếu engine chưa lưu)
- `legal_actions()`: danh sách `(row, col)` còn trống
- `make_move(row, col)`: trả về True nếu đi hợp lệ
- `result()`: None, `"DRAW"`, `"X"` hoặc `"O"`

## Cài đặt và chạy

Khuyến nghị dùng Python 3.11 để có sẵn wheel cho các thư viện trên Windows. Mở terminal tại thư mục dự án và cài đầy đủ dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Chạy giao diện:

```powershell
python main.py
```

`--board-size N` là số giao điểm theo mỗi chiều (cũng là số vị trí có thể đặt quân). Vì vậy bàn mặc định 9x9 có 8x8 khoảng vuông giữa các giao điểm. Ví dụ:

```powershell
# 9x9 giao điểm, tương đương 8x8 khoảng vuông
python main.py --board-size 9

# 9x9 khoảng vuông, tương đương 10x10 giao điểm
python main.py --board-size 10

# Bàn lớn hơn: 13x13 giao điểm, 12x12 khoảng vuông
python main.py --board-size 13
```

- Nhấn `1`: hai người chơi.
- Nhấn `2`: người chơi X đấu AI Random cấp 1 (O).
- Nhấn `3`: người chơi X đấu AI Heuristic cấp 2 (O).
- Nhấn `4`: Minimax với Alpha-Beta Pruning.
- Nhấn `5`: Monte Carlo Tree Search (MCTS).
- Nhấn `6`: AI Supervised; nếu chưa có checkpoint, tạm dùng Heuristic.
- Nhấn `T`: chạy giải round-robin giữa các AI trong nền.
- Nhấn `S`: xem bảng xếp hạng và thống kê giải gần nhất.
- Nhấn `R`: chơi lại.
- Nhấn `ESC`: thoát.

## Huấn luyện Policy-Value

Model dùng chung policy trunk với policy head và value head. Chế độ mặc định tự chơi kiểu AlphaZero: MCTS tạo phân phối visit-count làm policy target, kết quả ván tạo value target. Ví dụ:

```powershell
python -m training.train --games 20 --epochs 8 --board-size 11 --iterations 30 --cv-folds 3
```

Quy trình lưu riêng train/validation/test metrics và từng fold cross-validation trong checkpoint. Có thể chọn dữ liệu Heuristic bằng `--mode teacher`; tham số `--board-size`, `--rollout-depth`, `--candidate-limit`, `--iterations` và `--output` điều khiển kích thước bàn/tìm kiếm.

Chạy giao diện với bàn bất kỳ từ 1x1 trở lên bằng `python main.py --board-size 11`. Kích thước trong lệnh train và tournament cũng đếm giao điểm/vị trí đặt quân theo cùng quy ước. Checkpoint chỉ được dùng khi kích thước khớp; nếu không, agent dùng Heuristic.

## Đấu giải và kiểm thử

Giải ghi seed từng trận, ma trận đối đầu, win rate với Wilson 95% CI, Elo, độ trễ P50/P95 và trung bình mỗi nước, policy heatmap cùng trace board sau mỗi nước để replay. Chạy 100 ván mỗi cặp trên bàn 11x11:

```powershell
python -m evaluation.tournament --seeds 100 --board-size 11 --output evaluation/results/latest_tournament.json
```

Để chạy ablation one-factor-at-a-time cho depth, MCTS iterations, rollout depth và candidate limit:

```powershell
python -m evaluation.ablation --seeds 100 --depth 1,2,3 --iterations 25,50,100 --rollout-depth 6,12,18 --candidate-limit 5,7,9
```

Tăng `--seeds` lên đến 1000 để có mẫu lớn hơn. MCTS/minimax cũng có opening book kích thước bất kỳ, minimax transposition table và candidate generation bằng bitmask.

Chạy toàn bộ kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

## Luật exact-five

`would_win()` đếm chuỗi qua nước đi giả định. Một hướng chỉ thắng khi tổng số quân liên tiếp bằng đúng 5. Không yêu cầu đầu chuỗi mở, do đó chuỗi 5 bị chặn vẫn thắng. Chuỗi 6 trở lên không thắng theo hướng đó. Engine trong `game.py` vẫn là nơi quyết định kết quả ván đấu; logic trong agent chỉ giúp chọn nước đi.
