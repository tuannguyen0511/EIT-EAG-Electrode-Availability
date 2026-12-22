# Gói mã kiểm chứng của báo cáo phản biện nội bộ vòng 2 (dữ liệu KTC2023)

| Mục | Nội dung |
|---|---|
| **Báo cáo liên quan** | `Review_TIM_Tuan_2026_1_rev_Vong2.md`, bản 2.1 (01/12/2026) |
| **Bản thảo** | *Where Electrodes Fail Matters: Location-Resolved Evaluation of Learned Electrical Impedance Tomography Under Electrode Unavailability* (bản sửa 01/12/2026) |
| **Thực hiện** | Trợ lý nghiên cứu AI (Claude), theo yêu cầu của PGS.TS. Trần Trung Nghĩa |
| **Ngôn ngữ** | Python 3; chỉ cần `numpy` và `scipy` |
| **Trạng thái** | Toàn bộ gói đã được chạy lại từ một thư mục sạch; kết quả trùng với các con số "tính lại" trong báo cáo (Mục 8) |

> **Ghi chú (23/12/2026):** Gói này được thực hiện với sự hỗ trợ của trợ lý AI (Claude) và đã được nhóm tác giả xem lại và duyệt. Xem mục "AI support" trong `README.md` ở thư mục gốc.

---

## 1. Mục đích và phạm vi

Gói này chứa mã nguồn đã sinh ra các con số "tính lại" trong báo cáo. Mục đích là để nhóm tác giả:

1. lặp lại từng phép kiểm trên dữ liệu KTC2023 công khai và đối chiếu với nhật ký của lần chạy gốc;
2. thay mô hình thuận của người rà soát bằng mô hình của nhóm trước khi đưa bất kỳ kết quả nào vào bản thảo.

Gói **không** chứa:

- dữ liệu KTC2023 và mã đi kèm bộ dữ liệu (nhóm tải từ Zenodo, Mục 3); các tệp ở đây chỉ đọc mảng số, không gọi mã của bộ dữ liệu;
- trọng số và kết quả của mạng (người rà soát không có);
- các phép kiểm dựa trên hình của bản thảo (V6, V7), số học trên bảng của bản thảo (V8, V9) và tra cứu thư mục (V19 đến V21, Mục 9 của báo cáo).

## 2. Nội dung gói

**A. Bốn tệp dùng chung (viết ở vòng 1, là điều kiện đầu vào của các phép kiểm)**

| Tệp | Nội dung | Mục của báo cáo | Thời gian chạy |
|---|---|---|---|
| `s1_score_baselines.py` | Điểm KTC (trung bình hai SSIM theo lớp) và hàm đọc ground truth; chạy trực tiếp cho điểm của dự đoán toàn nền | V1; nền của Mục 4.5 | 12 s |
| `f1_fem.py` | Mô hình điện cực đầy đủ 2-D, phần tử tam giác bậc nhất; Jacobian tại σ = 1. Chạy một lần cho mỗi lưới | đầu vào của `c1`, `f2`, `n4`, `n7` | 5 s và 2 s |
| `c1_classical.py` | Cài đặt lại tái tạo tham chiếu: tuyến tính hóa, tiên nghiệm trơn, ngưỡng Otsu ba mức | V2 đến V4; Phụ lục C | 14 s |
| `f2_oed.py` | OED_D khi mất một điện cực, một cặp kề; độ nhạy theo tiên nghiệm và mức nhiễu | V14 đến V17 | 41 s |

**B. Mười hai tệp của vòng 2**

| Tệp | Nội dung | Mục của báo cáo | Thời gian chạy |
|---|---|---|---|
| `n1_gain.py` | Phần dư theo lớp kênh; ba định nghĩa hệ số; ĝ và độ chệch do vật thể; hệ số theo từng mẫu dòng; phần dư chồng chất của khung hiệu | 4.2(c), 4.3, 4.4; V10 đến V13; Phụ lục B | 4 s |
| `n2_superposition.py` | Phần dư chồng chất của từng khung tuyệt đối; mức nhiễu huấn luyện của bản thảo theo từng loại kênh | 4.2(c); V18 | dưới 1 s |
| `n2b_superposition_detail.py` | Phần dư theo lớp kênh; phép kiểm chỉ trên kênh không mang dòng; biên độ dòng của 76 mẫu | 4.2(c); P1-14 | dưới 1 s |
| `n2c_superposition_models.py` | Chẩn đoán dạng sai lệch: biên độ ghi trong tệp, biên độ đơn vị, hệ số tự do theo mẫu dòng | 4.2 | dưới 1 s |
| `n2d_duplicates.py` | Bốn mẫu dòng lặp và mười cặp đảo vai, theo từng khung | 4.2(a), (b) | dưới 1 s |
| `n2e_exchange.py` | Nhiễu ngẫu nhiên ước lượng từ mẫu dòng lặp; thành phần đổi dấu và không đổi dấu của cặp đảo vai | 4.2(a), (b); P1-09 | dưới 1 s |
| `n3_gt_sensitivity.py` | Điểm khi ground truth dịch 1 đến 3 điểm ảnh, giãn hoặc co 1 đến 2 điểm ảnh; phiên bản 2 so với phiên bản 3 | 4.7; V3, V4 | 129 s |
| `n4_twins.py` | Bản song sinh mô phỏng của 21 phantom cho tái tạo tham chiếu | 4.6; Phụ lục C | 39 s |
| `n5_contrast.py` | Hệ số biên độ α của đáp ứng vật thể theo bốn giả định độ dẫn | 4.1 | 5 s |
| `n6_metric_properties.py` | Lớp có mặt và lớp vắng mặt trong điểm KTC; sai số trọng tâm; tỉ lệ diện tích | 4.5 | 15 s |
| `n7_protocol_design.py` | OED_D cho các giao thức đối xứng quay | 4.7 | 28 s |
| `n8_objects.py` | Vật thể dùng lại giữa các phantom; phép kiểm thể tích nước bị chiếm chỗ; vật thể chung giữa tập huấn luyện và tập đánh giá | 4.3 | 15 s |

**C. Phần bổ sung khi đóng gói**

| Tệp | Nội dung |
|---|---|
| `n9_margin_bootstrap.py` | Các con số của P1-04 (khoảng bootstrap của mức vượt so với dự đoán toàn nền, tỉ lệ của biên 0,05, phân tầng theo mức). Khi lập báo cáo, phần này được tính trực tiếp, chưa lưu thành tệp. Thời gian chạy 9 s |
| `t2_tables.py` | Dựng hai bảng của Phụ lục B và Phụ lục C từ các tệp kết quả |
| `run_all.py` | Chạy toàn bộ theo đúng thứ tự phụ thuộc, ghi một nhật ký cho mỗi bước |
| `compare_with_expected.py` | So nhật ký của lần chạy mới với nhật ký của lần chạy gốc, theo từng con số |
| `expected/logs/` | 19 nhật ký của lần chạy gốc |
| `expected/results/` | Các tệp kết quả nhỏ của lần chạy gốc (bảng hệ số, α, song sinh, tái tạo tham chiếu, hai bảng phụ lục) |
| `requirements.txt` | Phiên bản đã dùng |

## 3. Dữ liệu cần có

Bộ dữ liệu KTC2023 trên Zenodo. Giải nén ra ba thư mục sau; tên thư mục cấp trên tùy chọn.

| Phiên bản | DOI | Thư mục dùng | Tệp được đọc |
|---|---|---|---|
| 3 | 10.5281/zenodo.10986692 | `Codes_Python/` | `Mesh_dense.mat`, `Mesh_sparse.mat`, `TrainingData/ref.mat`, `TrainingData/data1.mat` đến `data4.mat`, `GroundTruths/true1.mat` đến `true4.mat` |
| 3 | 10.5281/zenodo.10986692 | `EvaluationData_full/` | `evaluation_datasets/level1` đến `level7` (`ref.mat`, `data1.mat` đến `data3.mat`); `GroundTruths/level_1` đến `level_7` (`1_true.mat` đến `3_true.mat`) |
| 2 | 10.5281/zenodo.10418802 | `EvaluationData/` | chỉ `GroundTruths/level_1` đến `level_7` |

`run_all.py` kiểm tra sự có mặt của các tệp này trước khi chạy và báo tệp thiếu.

## 4. Môi trường

- Python 3 với `numpy` và `scipy`. Không cần gói nào khác.
- Lần chạy gốc: Python 3.13.18, numpy 2.5.3, scipy 1.18.1, Linux, 2 nhân, 7 GB RAM. Các phiên bản cũ hơn chưa được thử.
- Toàn bộ 19 bước mất khoảng 5,5 phút. Bộ nhớ đỉnh khoảng 0,7 GB (`f2_oed.py`, `c1_classical.py`). Thư mục kết quả khoảng 100 MB, chủ yếu là hai tệp Jacobian.

## 5. Cách chạy

```
pip install numpy scipy
python run_all.py --codes <...>/Codes_Python --full <...>/EvaluationData_full --v2 <...>/EvaluationData
python compare_with_expected.py results/logs
```

Tùy chọn của `run_all.py`:

| Tùy chọn | Tác dụng |
|---|---|
| `--results <thư mục>` | Nơi ghi kết quả và nhật ký. Mặc định: `results/` cạnh các tệp mã |
| `--only n1,n5` | Chỉ chạy các bước nêu tên. Tên bước: `s1`, `f1_dense`, `f1_sparse`, `c1`, `f2`, `n1`, `n2`, `n2b`, `n2c`, `n2d`, `n2e`, `n3` đến `n9`, `t2` |
| `--skip-existing` | Bỏ qua `f1_dense`, `f1_sparse`, `c1` khi tệp kết quả đã có |
| `--isolated` | Chạy từng bước với `python -I` |

Chạy riêng từng tệp: xem dòng `Usage` ở đầu tệp. Thứ tự phụ thuộc:

- `f1_fem.py` (hai lưới) → `c1_classical.py` → `n3`, `n6`, `n9`;
- `f1_fem.py` (lưới dày) → `f2_oed.py`; `f1_fem.py` (lưới thưa) → `n4`, `n7`;
- `n1_gain.py` → `n4`, `n8`, `t2`; `n5_contrast.py` và `n4_twins.py` → `t2`.

Các tệp ghi kết quả vào thư mục `results/` cạnh tệp mã, hoặc vào thư mục nêu trong biến môi trường `KTC_REVIEW_RESULTS`.

## 6. Kết quả mong đợi

Nhật ký đầy đủ của lần chạy gốc nằm ở `expected/logs/`. Các con số chính:

| Bước | Con số chính của lần chạy gốc | Chỗ dùng trong báo cáo |
|---|---|---|
| `s1` | Dự đoán toàn nền: tổng 6,6973, trung bình 0,3189 (ground truth phiên bản 3); tổng 6,6807 (phiên bản 2) | V1 |
| `c1` | Tái tạo tham chiếu: tổng 10,278, trung bình 0,4894 (phiên bản 3); tổng 9,693 (phiên bản 2) | V2, V4 |
| `f2` | Mất một điện cực: cực thu chung 30,6 đến 33,2; điện cực tiêm khác 15,2 đến 17,3; chỉ đo 3,8 đến 10,4. Cặp kề: 34,8 đến 37,4 và 17,3 đến 24,9. Tỉ số 4,68 | V14 đến V17 |
| `n1` | Tương quan với kênh mang dòng: 0,997; 0,981; 0,827. Hệ số: 0,9215 đến 1,0124. Phần dư kênh mang dòng: −7,98 % đến +0,50 %; từ 3 % trở lên ở 11/25. Độ chệch của ĝ: 0,9772 đến 1,0424. Khung hiệu: 22,0 dB (17,6 đến 26,5), gấp 8,9 lần mô hình nhiễu | 4.2(c), 4.3, 4.4 |
| `n2` | Khung tuyệt đối: 26,1 dB (24,7 đến 26,9), gấp 79 lần mô hình nhiễu (67 đến 92). Mức nhiễu huấn luyện: 53,6 đến 70,5 dB; 49,3 đến 55,7 dB; 43,1 đến 45,7 dB | 4.2(c); V18 |
| `n2b` | Biên độ dòng 1,4100 đến 1,5142; độ tản tương đối 1,87 % | P1-14 |
| `n2e` | σ ≈ 1,21·10⁻⁵; 102,5 dB dưới cực đại; 91,2 dB dưới giá trị hiệu dụng. Phần không đổi dấu: 0,062 (khung tham chiếu); 0,055 (0,033 đến 0,075) ở khung hiệu | 4.2(a), (b) |
| `n3` | Giãn, co 1 điểm ảnh: +0,0134 và −0,0143; 2 điểm ảnh: +0,0255 và −0,0293; phiên bản 2: −0,0279 | 4.7 |
| `n4` | Dữ liệu đo 0,4584; song sinh bão hòa 0,4610 (+0,0026; −0,0049 đến +0,0111); song sinh giữa dải 0,5440 (+0,0830; +0,0317 đến +0,1467) | 4.6 |
| `n5` | α trung vị [nhỏ nhất; lớn nhất]: 0,94 [0,77; 1,24]; 1,18 [0,85; 1,40]; 1,34 [1,08; 1,85]; 1,59 [1,15; 2,33] | 4.1 |
| `n6` | 13/21 phantom một lớp; SSIM lớp có mặt 0,359, lớp vắng mặt 0,780; 0,4894 thành 0,5575 (+0,0681); sai số trọng tâm 25,5 mm; tỉ lệ diện tích 1,95 | 4.5 |
| `n7` | KTC2023: 425,2; mất mát 15,2 đến 32,7 (7,7 %). Đối xứng, 76 mũi tiêm: 427,6; 17,1 đến 20,5 (4,8 %) | 4.7 |
| `n8` | 13 vật thể dùng lại; độ tản phần dư trong cùng vật thể: trung vị 3,23, lớn nhất 8,48 điểm %; phép hoán vị p = 0,183; tương quan với thể tích bị chiếm chỗ −0,10; 7 phantom đánh giá có vật thể chung với tập huấn luyện | 4.3 |
| `n9` | Mức vượt 0,1705; khoảng phân vị 0,069 đến 0,265; BCa 0,061 đến 0,259; phân tầng 0,098 đến 0,241; biên 0,05 bằng 72,0 % cận dưới (81,6 % theo BCa) | P1-04 |

Dung sai khi so sánh:

- `compare_with_expected.py` coi hai số thập phân là khớp khi lệch không quá 1,5 đơn vị ở chữ số cuối được in, hoặc không quá 0,5 % tương đối. Số nguyên (số đếm) phải bằng nhau hoặc lệch không quá 0,5 %. Các dòng ghi thời gian chạy và đường dẫn được bỏ qua.
- Các bước chỉ gồm đại số tuyến tính (`f1`, `c1`, `f2`, `n1`, `n2*`, `n3`, `n5`, `n6`, `n7`) có thể lệch ở chữ số cuối khi đổi phiên bản numpy, scipy hoặc thư viện BLAS.
- `n4` (nhiễu mô phỏng), `n8` (hoán vị) và `n9` (bootstrap) dùng hạt giống cố định. Kết quả trùng khi cùng phiên bản numpy; với phiên bản khác có thể lệch trong sai số Monte Carlo (khoảng 0,001 với các khoảng tin cậy).

## 7. Mô hình và giới hạn

- **Mô hình thuận.** Mô hình điện cực đầy đủ 2-D, phần tử tam giác bậc nhất trên hai lưới của bộ dữ liệu (3766 và 1602 nút), trở kháng tiếp xúc 10⁻⁶, độ dẫn theo phần tử gán từ ground truth tại trọng tâm phần tử. Mô hình này khác mô hình của nhóm tác giả; các tỉ số (α, tương quan giữa các lớp kênh) ít nhạy với khác biệt đó hơn các giá trị tuyệt đối.
- **OED_D.** Giá trị tuyệt đối phụ thuộc lưới và mô hình nhiễu. `f2_oed.py` dùng lưới dày và điện áp tham chiếu đo được (tổng 423,9). `n7_protocol_design.py` dùng lưới thưa và điện áp mô phỏng (tổng 425,2), vì phải dựng điện áp cho các mũi tiêm không có trong dữ liệu.
- **Tái tạo tham chiếu và thang điểm** được cài đặt lại theo mô tả công bố, không dùng mã của bộ dữ liệu. Điểm lệch khoảng 0,002 so với con số của bản thảo (0,4894 so với 0,4910).
- **Độ tương phản.** α dựa trên ground truth dạng ảnh và mô hình 2-D; sai số hình học và hiệu ứng 3-D làm α dao động quanh 1 ngay cả với giả định bão hòa.
- **Nhiễu ngẫu nhiên** chỉ được ước lượng từ bốn mẫu dòng lặp trong cùng một khung.
- **Vật thể dùng lại** được nhận dạng từ hình dạng trong ground truth (lớp, diện tích, hai trục của elip tương đương, dung sai 4 %); nhóm xây dựng bộ dữ liệu chưa xác nhận.
- **Bảng 2 của bài mô tả KTC2023** (doi: 10.3934/ammc.2024009): bảy tổng theo mức ghi trong `t2_tables.py` được đọc qua công cụ trích xuất trang web, cần đối chiếu bản gốc trước khi trích.

## 8. Khác biệt so với mã đã chạy khi lập báo cáo

1. **Đường dẫn.** Các tệp được gom về một thư mục. Chỉ các dòng về thư mục mô-đun dùng chung, thư mục kết quả và đối số dòng lệnh được sửa. Sau khi sửa, kết quả trùng từng bit với các mảng đã dùng cho báo cáo (hai tệp Jacobian, tái tạo tham chiếu, bảng hệ số, α, song sinh, mẫu dòng lặp, chồng chất); hai bảng phụ lục trùng từng ký tự.
2. **Dòng tổng kết bổ sung.** Một số con số của báo cáo được tính trực tiếp trong phiên làm việc, chưa nằm trong tệp. Chúng được thêm vào `n1`, `n2`, `n2e`, `n8` dưới chú thích `added for the bundle` và đều tái lập đúng: 22,0 dB, 8,9 lần và ρ = 0,95 của khung hiệu; số phantom lệch từ 3 % và từ 6 %; tương quan theo mức −0,32; sai số tỉ lệ 3,82 % thành 1,20 %; mức nhiễu huấn luyện theo kênh; tỉ số 36 đến 1151 lần của dải nhiễu thử; điểm 0,716 giữa hai ground truth giống nhau nhất.
3. **`n9_margin_bootstrap.py` là tệp viết mới.** Bản đầu của báo cáo ghi khoảng 0,068 đến 0,266 và 0,096 đến 0,241, tính với 10⁴ lần lấy mẫu. Tệp này dùng 2·10⁵ lần và cho 0,069 đến 0,265 và 0,098 đến 0,241. Chênh lệch nằm trong sai số Monte Carlo của lần tính đầu (dòng cuối của nhật ký `n9`). Bản 2.1 của báo cáo đã dùng các con số mới; kết luận của P1-04 không đổi.
4. **`n8_objects.py`.** Hai dòng in được định dạng lại để nhật ký không phụ thuộc phiên bản numpy; đối số thứ tư nay là thư mục `TrainingData`.
5. **`n1_gain.py`.** Bảng lưu trong `gain_tables.npz` có thêm cột thứ 18 (phần dư do mô hình nhiễu dự đoán cho khung hiệu); 17 cột đầu không đổi.
6. **Kiểm tra gói.** Tệp nén được giải ra một thư mục mới và chạy bằng `run_all.py` với thiết lập mặc định: 19/19 bước hoàn tất trong 303 s, và `compare_with_expected.py` báo cả 19 nhật ký khớp. Công cụ so sánh cũng được thử với nhật ký bị sửa (đổi một con số, đổi một số đếm, xóa một dòng) và phát hiện cả ba.

## 9. Khi dùng trong bản thảo

- Mã trong gói do một trợ lý AI viết. Nhóm tác giả cần kiểm tra lại, chạy với mô hình của mình và chịu trách nhiệm về kết quả.
- Nếu mã hoặc kết quả từ gói này được đưa vào bản thảo, phần đó thuộc phạm vi khai báo sử dụng AI trong mục Acknowledgment (P0-02 của báo cáo).
- Bộ dữ liệu và bài mô tả cần được trích như trong bản thảo: tài liệu [23] (Zenodo, phiên bản 3) và [20].
