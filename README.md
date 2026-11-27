## Cấu trúc dự án

```text
Co-Caro/
├── main.py                  # Điểm khởi động giao diện Pygame
├── core/                    # Lõi logic dùng chung
│   ├── board.py             # Ma trận bàn cờ và thao tác cơ bản
│   ├── game.py              # Trạng thái ván, lượt đi và luật thắng
│   └── __init__.py
├── agents/                  # Các chiến lược và AI
│   ├── random_agent.py
│   ├── heuristic_agent.py
│   ├── minimax_agent.py
│   ├── mcts_agent.py
│   ├── supervised_agent.py
│   ├── search_utils.py
│   └── opening_book.py
├── training/                # Tạo dữ liệu và huấn luyện model
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── evaluation/              # Giải đấu, replay và thống kê
│   ├── tournament.py
│   ├── ablation.py
│   ├── replay.py
│   ├── statistics.py
│   └── results/             # Kết quả giải gần nhất
├── ui/                      # Thành phần giao diện Pygame
│   └── interface.py
├── tests/                   # Kiểm thử board, game và agent
├── data/                    # Dữ liệu thô và dữ liệu đã xử lý
├── models/checkpoints/      # Checkpoint model đã huấn luyện
├── assets/report/           # Tài liệu và tài sản báo cáo
├── requirements.txt         # Thư viện Python
├── board.py                 # Tương thích cũ: re-export Board
├── game.py                  # Tương thích cũ: re-export CaroGame
└── README.md
```

Luồng truy cập chính:

- `main.py` khởi tạo Pygame và điều phối giao diện, lượt chơi và lựa chọn AI.
- `core/` chứa engine bàn cờ độc lập với giao diện và agent.
- `agents/` chỉ phụ trách tạo nước đi; không quyết định kết quả ván đấu.
- `training/` sinh dữ liệu, huấn luyện policy-value và lưu checkpoint.
- `evaluation/` tổ chức đối kháng, đo thống kê và xuất kết quả.
- `tests/` kiểm tra các thành phần cốt lõi bằng `unittest`.

Các import trong mã nguồn mới nên dùng `core.board`, `core.game` và các package con tương ứng. Hai file `board.py` và `game.py` ở thư mục gốc chỉ được giữ lại để tương thích với phiên bản hoặc script cũ.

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

## Hướng dẫn sử dụng

### 1. Cài đặt môi trường

Yêu cầu Python 3.11. Từ thư mục gốc của dự án:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell không cho phép kích hoạt môi trường ảo, có thể chạy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Môi trường ảo không cần kích hoạt vẫn có thể chạy bằng đường dẫn trực tiếp:

```powershell
.venv\Scripts\python.exe main.py
```

### 2. Chơi game

Chạy giao diện mặc định với bàn 9×9:

```powershell
python main.py
```

Chạy với kích thước bàn tùy chọn:

```powershell
python main.py --board-size 11
```

Giá trị `--board-size` là số giao điểm theo mỗi chiều. Bàn sẽ có kích thước `N × N`, ví dụ `11` tạo ra 11 hàng và 11 cột giao điểm.

Trong màn hình menu:

| Phím | Chức năng |
|---|---|
| `1` | Hai người chơi đấu với nhau |
| `2` | Người chơi X đấu AI Random |
| `3` | Người chơi X đấu AI Heuristic |
| `4` | Người chơi X đấu AI Minimax |
| `5` | Người chơi X đấu AI MCTS |
| `6` | Người chơi X đấu AI đã huấn luyện; dùng Heuristic nếu chưa có model phù hợp |
| Chuột trái | Đặt quân vào giao điểm gần vị trí nhấp nhất |
| `R` | Bắt đầu lại hoặc chơi lại |
| `T` | Chạy giải round-robin giữa các AI |
| `S` | Xem bảng xếp hạng và kết quả giải gần nhất |
| `ESC` | Thoát chương trình |

Người chơi X và O lần lượt đi khi đang ở chế độ hai người. Khi đấu AI, người chơi luôn là X và AI là O. Nhấn `R` để reset bàn sau hoặc trong ván đang chơi.

### 3. Huấn luyện model

Huấn luyện mặc định bằng dữ liệu tự sinh từ MCTS:

```powershell
python -m training.train --games 20 --epochs 8 --board-size 11 --iterations 30 --cv-folds 3
```

Một số tùy chọn thường dùng:

```text
--games             Số ván dữ liệu tự sinh
--epochs            Số epoch huấn luyện
--board-size        Kích thước bàn, tính theo số giao điểm
--iterations        Số vòng MCTS cho mỗi lượt
--rollout-depth     Độ sâu mô phỏng
--candidate-limit   Số nước ứng viên được xét
--cv-folds          Số fold cross-validation
--mode teacher      Dùng dữ liệu do Heuristic tạo thay cho MCTS tự chơi
--output            Đường dẫn lưu checkpoint
```

Ví dụ huấn luyện bằng dữ liệu từ Heuristic:

```powershell
python -m training.train --mode teacher --games 20 --epochs 8 --board-size 11 --output models/checkpoints/caro_policy.pt
```

Checkpoint chỉ được Supervised Agent sử dụng khi kích thước bàn của checkpoint trùng với bàn đang chơi.

### 4. Chạy giải đấu AI

Chạy giải round-robin mặc định:

```powershell
python -m evaluation.tournament --seeds 100 --board-size 11
```

Chỉ định file lưu kết quả:

```powershell
python -m evaluation.tournament --seeds 100 --board-size 11 --output evaluation/results/latest_tournament.json
```

Tăng `--seeds` để tăng số mẫu; mỗi seed tương ứng một seed cho quá trình sinh kết quả từng trận.

Chạy ablation để so sánh ảnh hưởng của từng tham số:

```powershell
python -m evaluation.ablation --seeds 100 --depth 1,2,3 --iterations 25,50,100 --rollout-depth 6,12,18 --candidate-limit 5,7,9
```

### 5. Chạy kiểm thử

Chạy toàn bộ bài kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

Chạy một file kiểm thử cụ thể:

```powershell
python -m unittest tests.test_game -v
python -m unittest tests.test_advanced_agents -v
```

### 6. Lưu ý

- Luôn chạy lệnh từ thư mục gốc `Co-Caro` để import package hoạt động đúng.
- Trên Windows, các lệnh Python có thể dùng `py -3.11` thay cho `python` nếu máy có nhiều phiên bản Python.
- Dữ liệu huấn luyện và kết quả giải có thể cần thư mục đích tồn tại; nếu không tồn tại, thư mục sẽ được tạo bởi chương trình.
- Nếu AI Supervised không tìm thấy checkpoint phù hợp, chương trình tự sử dụng Heuristic Agent.
