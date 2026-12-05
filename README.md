# MORL continuous-control benchmark

Dự án benchmark CAPQL, PGMORL và MORL/D trên ba môi trường robot liên tục hai mục tiêu của MO-Gymnasium. Mỗi run dùng một process riêng, ghi Pareto front định kỳ vào CSV và lưu checkpoint cuối có thể tải lại để inference.

## Cài đặt

Khuyến nghị Python 3.11 hoặc 3.12 và một virtual environment riêng. Cài PyTorch phù hợp với CPU/GPU của máy trước, sau đó chạy:

```bash
python -m pip install -r requirements.txt
python -m pip install morl-baselines==1.3.0 --no-deps
python -m pip install -e .
```

Các file CLI cũng hỗ trợ chạy trực tiếp khi chưa cài editable: chúng tự xác định thư mục gốc dự án từ vị trí file. Các thư viện phụ thuộc vẫn cần được cài trong Python đang sử dụng.

Trên máy không có kết nối mạng trong bước build isolation, dùng:

```bash
python -m pip install -e . --no-build-isolation
```

`morl-baselines` được cài với `--no-deps` vì bản 1.3.0 khai báo `pycddlib` cho mọi nền tảng; dependency đó không được ba thuật toán trong benchmark này sử dụng và thường cần Visual C++ khi cài trên Windows.

## Thiết lập benchmark đã khóa

| Thành phần | Giá trị |
|---|---|
| Thuật toán | CAPQL, PGMORL, MORL/D |
| MORL/D | MOSAC, weighted-sum, SER |
| Môi trường | `mo-walker2d-v5`, `mo-hopper-2obj-v5`, `mo-halfcheetah-v5` |
| Training seed | 0, 1, 2, 3, 4 |
| Training budget | 8.000.000 transition/run, gồm cả warmup |
| Periodic evaluation | mỗi 320.000 transition, 5 episode/candidate |
| Final evaluation | 10 episode/candidate |
| Candidate | tối đa 50 |
| Return | tổng vector reward không discount, sau đó lấy mean theo episode |
| Checkpoint | model cuối |

Reference point nội bộ của PGMORL/MORL/D được khóa ở `[-100, -100]`, phù hợp thiết lập benchmark MORL-Baselines cho các môi trường robot hai mục tiêu tương ứng. Đây là tham số nội bộ của thuật toán; reference point dùng tính HV sau này sẽ được quyết định riêng.

PGMORL tiến theo một iteration nguyên vẹn. Vì vậy mốc periodic và timestep cuối của PGMORL là biên iteration đầu tiên đạt hoặc vượt ngưỡng. CSV luôn ghi timestep thực tế. Rollout nội bộ của PGMORL và MORL/D phục vụ archive/predictor được đếm riêng trong checkpoint và không cộng vào training budget.

## Training

Một thuật toán, một seed, cả ba môi trường:

```bash
python training/train_pipeline.py --algo pgmorl --seeds 1
```

Một thuật toán, năm seed, một môi trường:

```bash
python training/train_pipeline.py --algo capql --seeds 0 1 2 3 4 --env mo-walker2d-v5
```

Toàn bộ 45 run:

```bash
python training/train_pipeline.py --algo all --seeds 0 1 2 3 4
```

Pipeline chạy tuần tự và tiếp tục sang run kế tiếp nếu một run lỗi. Mặc định, file đã tồn tại làm run tương ứng thất bại rõ ràng. Chỉ dùng `--overwrite` khi muốn train lại và thay thế artifact cũ. Training và final evaluation mặc định dùng GPU NVIDIA (`--device cuda`), yêu cầu PyTorch nhận được CUDA. Có thể chọn `--device cpu` để dùng CPU hoặc `--device auto` để tự chọn thiết bị.

Kết quả training nằm tại:

```text
training/log/<algo>_<seed>_<env>.csv
training/model/<algo>_<seed>_<env>.pt
```

CSV chỉ có ba cột:

```csv
timestep,objective_1,objective_2
```

Mỗi dòng là vector mean return của một candidate không bị trội. Một timestep có thể có nhiều dòng.

## Final evaluation

Không truyền cờ sẽ đánh giá toàn bộ 27 checkpoint (3 thuật toán × 3 môi
trường × training seed 0, 1, 2):

```bash
python final_eval/final_eval.py
```

Một checkpoint:

```bash
python final_eval/final_eval.py --algo pgmorl --seed 1 --env mo-walker2d-v5
```

Các cờ là độc lập. Ví dụ `--algo capql` sẽ đánh giá CAPQL trên cả ba seed
và cả ba môi trường. Mặc định, mỗi candidate chạy 10 episode với evaluation
seed 200000–200009. CAPQL dùng 50 preference phân bố đều trên simplex hai
mục tiêu; PGMORL và MORL/D dùng các policy đã lưu trong checkpoint, tối đa 50.
Policy chạy deterministic và không có cập nhật network trong evaluation.

Mỗi CSV chỉ chứa các mean-return vector không bị trội, cùng candidate và
preference tạo ra chúng:

```text
final_eval/result/<algo>_<seed>_<env>.csv
```

Nếu checkpoint thiếu hoặc không tương thích, run đó báo lỗi và không tạo CSV dở dang.

## Final metrics

Sau khi đã có các CSV final evaluation, chạy:

```bash
python final_eval/calculate_metrics.py
```

Script tạo hai file:

```text
final_eval/result/metrics.csv
final_eval/result/metrics_summary.csv
```

`metrics.csv` chứa HV, PGMORL Sparsity và EUM của từng training seed.
`metrics_summary.csv` chứa mean và sample standard deviation qua các seed.
EUM dùng 50 preference phân bố đều. HV dùng một reference point chung cho
mọi run trong cùng môi trường: empirical nadir của toàn bộ CSV trừ thêm 5%
range; reference point thực tế được ghi vào cả hai file để kết quả có thể tái
lập. Hãy tính metrics lại sau khi đủ toàn bộ 27 CSV, vì thêm front mới có thể
làm thay đổi empirical reference point. IGD và cardinality không được tính.

## Pareto plot và bảng tổng hợp (native/naive)

Sau khi đủ 27 CSV final evaluation, chạy:

```bash
python final_eval/plot_results.py
```

Script dùng toàn bộ native Pareto front của mỗi run, không cân bằng số nghiệm
giữa các thuật toán. Kết quả nằm trong `final_eval/result/report/`:

```text
pareto_fronts_native.png
summary_table_native.csv
summary_table_native.png
```

Trong hình Pareto, mỗi đường là Pareto front không bị thống trị của hợp nghiệm
từ ba training seed của thuật toán tương ứng. Bảng báo cáo `mean ± sample std`
qua ba seed cho HV (cao hơn tốt hơn), EUM (cao hơn tốt hơn) và Sparsity
(thấp hơn tốt hơn).
Nếu chỉ muốn xem một tập CSV chưa đủ 27 run, thêm cờ `--allow-partial`.

## Kiểm thử

```bash
python -m pytest
```

Các test kiểm tra ba environment, Pareto filtering, candidate limiting, phép tính mean vector return, schema CSV, lịch periodic evaluation, checkpoint I/O và ánh xạ của pipeline. Các tham số CLI ngân sách nhỏ trong ba file `train_*.py` chỉ phục vụ smoke test; benchmark chính dùng giá trị mặc định đã khóa ở `training/config.py`.
