# Học tăng cường đa mục tiêu cho điều khiển robot

Dự án này so sánh **CAPQL, PGMORL và MORL/D** trên ba mô hình robot có chân trong MuJoCo. Câu hỏi nghiên cứu là mỗi thuật toán học được những cách điều khiển nào khi robot phải cân bằng hai mục tiêu, chẳng hạn tiến nhanh và hạn chế chi phí điều khiển. Repo theo dõi chất lượng nghiệm trong quá trình huấn luyện, đánh giá lại các chính sách cuối cùng và mô phỏng cách các robot thực sự di chuyển.

| Robot | Môi trường MO-Gymnasium | Hai mục tiêu của môi trường |
| --- | --- | --- |
| Walker2d | `mo-walker2d-v5` | Vận tốc tiến và chi phí điều khiển |
| Hopper | `mo-hopper-2obj-v5` | Tiến về phía trước và độ cao bật nhảy, có tính chi phí điều khiển vào từng mục tiêu |
| HalfCheetah | `mo-halfcheetah-v5` | Vận tốc tiến và chi phí điều khiển |

Mỗi chính sách là một cách chọn hành động dựa trên trạng thái của robot. Một chính sách có thể giúp robot đi nhanh hơn nhưng đòi hỏi tác động điều khiển lớn hơn. **Mặt Pareto** tập hợp các nghiệm mà trong số các nghiệm đang xét, không có nghiệm nào tốt hơn ở một mục tiêu mà vẫn đạt ít nhất cùng mức ở mục tiêu còn lại. Khi mô phỏng lại, repo đo vận tốc và công cơ học trực tiếp từ chuyển động của robot.

## Quy trình thực thi

```mermaid
flowchart TD
    A["Chọn thuật toán, robot và seed huấn luyện"]
    B["Huấn luyện chính sách bằng cách tương tác với môi trường"]
    C["Đánh giá định kỳ khi đang huấn luyện"]
    D["Vẽ quá trình thay đổi chất lượng mặt Pareto"]
    E["Lưu mô hình cuối"]
    F["Chạy lại mô hình trên các episode đánh giá cuối"]
    G["Lọc nghiệm bị trội và tổng hợp mặt Pareto"]
    H["Vẽ mặt Pareto và tính chỉ số đánh giá cuối"]
    I["Chọn một nghiệm cân bằng cho mỗi cặp thuật toán và robot"]
    J["Mô phỏng lại 9 chính sách đã chọn"]
    K["Xuất bảng số liệu, đồ thị vận tốc và công tích lũy, GIF"]

    A --> B
    B --> C --> D
    B --> E --> F --> G
    G --> H
    G --> I --> J --> K
```

1. **Huấn luyện và theo dõi.** Mỗi tổ hợp thuật toán, robot và seed được huấn luyện riêng. Ở mỗi mốc định kỳ, repo chạy thử các chính sách hiện có, tính trung bình tổng phần thưởng theo từng mục tiêu và lưu mặt Pareto vào CSV.
2. **Đánh giá cuối.** Repo tải mô hình cuối, chạy 10 episode cho mỗi ứng viên và lưu các nghiệm không bị trội. CAPQL tạo ứng viên từ các vector trọng số phân bố đều. PGMORL và MORL/D lấy chính sách từ checkpoint.
3. **Chọn nghiệm để mô phỏng.** Với mỗi robot, repo chuẩn hóa min–max hai mục tiêu trên cùng thang đo, dùng chung cận cho cả ba thuật toán. Từ mặt Pareto gộp các seed của từng thuật toán, repo chọn nghiệm gần đường chéo `y = x` nhất, nơi hai mục tiêu có giá trị chuẩn hóa bằng nhau.
4. **Đo chuyển động.** Repo chạy lại mỗi chính sách đã chọn và ghi vận tốc tiến, độ dời tiến ròng, thời gian và công cơ học dương tích lũy.

## Cài đặt và chạy lại

Dùng Python 3.11 hoặc 3.12 trong môi trường ảo. Nếu chạy trên GPU NVIDIA, cài bản PyTorch hỗ trợ CUDA của máy trước.

```bash
python -m pip install -r requirements.txt
python -m pip install morl-baselines==1.3.0 --no-deps
python -m pip install -e .
```

MORL-Baselines 1.3.0 khai báo `pycddlib`, một phụ thuộc ba thuật toán trong repo không sử dụng. Cờ `--no-deps` giúp tránh phải biên dịch gói này trên Windows. Có thể thêm `--no-build-isolation` vào lệnh cài editable khi môi trường build đã có các gói cần thiết.

### Huấn luyện và vẽ chỉ số định kỳ

```bash
python training/train_pipeline.py --algo all --seeds 0 1 2
python training/calculate_training_metrics.py
python training/plot_training_metrics.py
```

Bộ thí nghiệm của bài báo gồm **27 lượt huấn luyện** từ 3 thuật toán, 3 môi trường và 3 seed. Mỗi lượt có ngân sách **4.000.000 bước**, đánh giá định kỳ mỗi **400.000 bước**, tối đa **50 ứng viên** và **5 episode mỗi ứng viên**. PGMORL đánh giá ở biên vòng lặp đầu tiên đạt hoặc vượt mốc, nên CSV ghi số bước thực tế. Nếu bỏ `--seeds`, pipeline huấn luyện mặc định cả 5 seed từ 0 đến 4. Để thu hẹp phạm vi, dùng `--algo capql --seeds 0 --env mo-walker2d-v5`.

Checkpoint lưu trong `training/model/`, CSV định kỳ trong `training/log/` và đồ thị huấn luyện trong [training/plots](training/plots/). Điểm tham chiếu mặc định dùng tính hypervolume định kỳ là `[-100, -100]`.

### Đánh giá cuối, chọn nghiệm và mô phỏng

Chạy các lệnh từ thư mục gốc. Bộ CSV đánh giá cuối và các kết quả trong phần dưới đã có sẵn. Để đánh giá hoặc mô phỏng lại, cần checkpoint tương ứng trong `training/model/`.

```bash
python final_eval/final_eval.py --overwrite
python final_eval/calculate_metrics.py --overwrite
python final_eval/plot_results.py
python final_eval/select_pareto_candidates.py
python -m final_eval.measure_selected_stops
python final_eval/plot_selected_rollouts.py
```

Đánh giá cuối mặc định dùng 27 checkpoint ứng với seed 0, 1 và 2. Các lệnh có `--overwrite` ở trên dùng để thay thế CSV khi chạy lại. `plot_results.py` xuất hình mặt Pareto gộp qua các seed và bảng trung bình ± độ lệch chuẩn của Hypervolume (HV), Sparsity và Expected Utility Metric (EUM). HV cuối dùng một điểm tham chiếu chung cho từng môi trường, lấy từ các mặt Pareto cuối với biên 5%. Có thể dùng `--allow-partial` khi chỉ cần vẽ từ một phần dữ liệu.

Training mặc định dùng CUDA. Final evaluation mặc định tự chọn thiết bị. Có thể thêm `--device cpu` vào lệnh huấn luyện hoặc đánh giá cuối.

Để xuất GIF một nghiệm, lấy `model` và `id` từ kết quả của script chọn nghiệm. Ví dụ dưới đây ghi chính sách CAPQL đã chọn cho Walker2d. Chế độ `--until-fall` áp dụng quy tắc dừng của mô phỏng, với thời lượng ghi GIF tối đa 60 giây.

```bash
python -m simulation.record_policy_gif --model capql_0_mo-walker2d-v5 --id capql_weight_029 --until-fall
```

Chạy kiểm thử bằng `python -m pytest`.

## Kết quả thí nghiệm

### Chất lượng mặt Pareto

Trong các thí nghiệm của bài báo, MORL/D nhìn chung đạt hypervolume cao hơn trong quá trình huấn luyện. CAPQL thường có sparsity thấp hơn, tức khoảng cách giữa các nghiệm có xu hướng đồng đều hơn. Có thể đối chiếu qua [đồ thị Hypervolume theo bước huấn luyện](training/plots/hypervolume_comparison.png) và [đồ thị Sparsity](training/plots/sparsity_comparison.png).

![Mặt Pareto ở bước đánh giá cuối của Walker2d, Hopper và HalfCheetah](final_eval/result/report/pareto_fronts_native.png)

*Hình mặt Pareto gộp các nghiệm không bị trội từ ba seed của mỗi thuật toán. [Bảng chỉ số đánh giá cuối](final_eval/result/report/summary_table_native.csv) tổng hợp chỉ số tính riêng theo từng seed.*

### Mô phỏng các chính sách đã chọn

![Vận tốc tiến và công cơ học dương tích lũy theo thời gian của Walker2d, Hopper và HalfCheetah](final_eval/result/report/selected_policy_rollouts_2rows_3cols.png)

*Mỗi cột là một robot. Hàng trên là vận tốc tiến (m/s), hàng dưới là công cơ học dương tích lũy (kJ). Xem thêm [hình 3 hàng × 2 cột](final_eval/result/report/selected_policy_rollouts.png) và [9 GIF mô phỏng](simulation/gifs/).*

Mỗi chính sách được quan sát tối đa **300 giây** với seed mô phỏng `200000`. Mô phỏng dừng sớm khi cùng một bộ phận tiếp xúc sàn liên tục ít nhất **2 giây** và độ dời tiến ròng trong **10 giây** gần nhất nhỏ hơn **1 mét**. Vận tốc tiến trung bình bằng độ dời tiến ròng chia cho thời gian quan sát. Công trên mỗi mét cho biết robot cần bao nhiêu công cơ học dương để tiến ròng một mét. [CSV đầy đủ](final_eval/result/report/selected_policy_stop_times.csv)

| Robot | Thuật toán | Thời gian quan sát (s) | Độ dời tiến ròng (m) | Vận tốc tiến TB (m/s) | Công dương tích lũy (kJ) | Công/mét tiến ròng (J/m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Walker2d | CAPQL | 130,360 | 343,633 | 2,636 | 52,964 | 154,128 |
| Walker2d | PGMORL | 111,256 | 293,435 | 2,637 | 46,591 | 158,776 |
| Walker2d | MORL/D | 300 | 872,327 | **2,908** | 132,097 | **151,431** |
| Hopper | CAPQL | 300 | 664,198 | 2,214 | 138,383 | **208,346** |
| Hopper | PGMORL | 300 | 658,981 | 2,197 | 146,784 | 222,745 |
| Hopper | MORL/D | 300 | 690,324 | **2,301** | 226,619 | 328,279 |
| HalfCheetah | CAPQL | 300 | 2373,179 | **7,911** | 360,294 | **151,819** |
| HalfCheetah | PGMORL | 300 | 1054,749 | 3,516 | 852,705 | 808,443 |
| HalfCheetah | MORL/D | 300 | 1943,597 | 6,479 | 393,804 | 202,616 |

- **Walker2d.** MORL/D duy trì chuyển động đủ 300 giây với vận tốc tương đối ổn định, đi xa nhất và dùng ít công nhất trên mỗi mét tiến ròng. CAPQL và PGMORL là hai chính sách duy nhất trong chín chính sách chạm điều kiện dừng trước 300 giây.
- **Hopper.** MORL/D có vận tốc tiến trung bình cao nhất, đạt 2,301 m/s. CAPQL có công trên mỗi mét thấp nhất, ở mức 208,346 J/m.
- **HalfCheetah.** CAPQL có vận tốc tiến trung bình cao nhất, đạt 7,911 m/s, đồng thời dùng ít công nhất trên mỗi mét tiến ròng. PGMORL có công trên mỗi mét cao nhất trong ba chính sách.
- **Theo thời gian.** Công cơ học dương tích lũy nhìn chung tăng gần tuyến tính. Độ dốc thay đổi rõ hơn ở giai đoạn trước khi CAPQL và PGMORL dừng trên Walker2d.

Xét theo công trên mỗi mét tiến ròng, kết quả phù hợp với nhận xét trong bài báo. Trong **các chính sách được chọn để mô phỏng**, MORL/D hiệu quả nhất trên Walker2d, còn CAPQL hiệu quả nhất trên Hopper và HalfCheetah.

### GIF mô phỏng các chính sách có công trên mỗi mét thấp nhất

**Walker2d · MORL/D · 151,431 J/m**

![GIF mô phỏng Walker2d với chính sách MORL/D](simulation/gifs/morld_2_mo-walker2d-v5_archive_007_episode_200000_until_fall.gif)

**Hopper · CAPQL · 208,346 J/m**

![GIF mô phỏng Hopper với chính sách CAPQL](simulation/gifs/capql_1_mo-hopper-2obj-v5_capql_weight_032_episode_200000_until_fall.gif)

**HalfCheetah · CAPQL · 151,819 J/m**

![GIF mô phỏng HalfCheetah với chính sách CAPQL](simulation/gifs/capql_1_mo-halfcheetah-v5_capql_weight_010_episode_200000_until_fall.gif)
