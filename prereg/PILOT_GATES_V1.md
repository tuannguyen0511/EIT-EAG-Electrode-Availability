# PILOT_GATES_V1 — Locked go/no-go gates

Lock date: 2026-10-21

Source: `00_docs/plan/EIT_EAG_MASTER_PLAN_W1_V2_2026-10-21.md`

Source SHA256: `bdb08efc1a7aebf1601ad404dd5ad2523864b823bed4902dc390303d00029318`

The section below is copied verbatim from the source plan.

---

## 2. Cổng go/no-go (khóa trước khi chạy) [DECIDE: chốt ngưỡng ở Ngày 0]

| Cổng | Câu hỏi | Tiêu chí đạt (đề xuất) |
|---|---|---|
| **G1 – Pipeline** | Dữ liệu và mask có đúng không? | (a) Hàm `mask_ktc_official(level)` sao chép đúng logic `main.py` và cho **513** phép đo hợp lệ ở level 7, khớp với Räsänen et al. (2024) (level 1 = 2356). Hàm `mask_physical` trùng với `mask_ktc_official` ở cả 7 level. **Không** mở `EvaluationData*`. (b) Một lần chạy forward FEM khớp với `main.py` (dùng `ref.mat` + nước đồng nhất), sai lệch tương đối < 1e-6. (c) Tốc độ sim đủ để sinh 6k mẫu trong ≤ 1 ngày |
| **G2 – Baseline học được** | Mạng đơn giản có tái tạo được không? | Trên sim test, với đủ dữ liệu: điểm KTC trung bình ≥ **0.70**, và điểm giảm đơn điệu theo *k* (Spearman ρ < 0 với p < 0.01) |
| **G3 – Có tín hiệu H2** | Vị trí có quan trọng khi giữ *k* cố định không? | **Đơn vị phân tích:** score KTC của mỗi cặp (mẫu sim test × mask), lấy trung bình qua 3 seed. **G3(a), mô tả:** với mỗi k ∈ {6, 8, 10}, khoảng chênh (max − min) giữa điểm trung bình của 4 họ mask (C, D, P, R) phải > 2 × độ lệch seed. Độ lệch seed = giá trị lớn nhất, qua các họ, của (max − min) điểm trung bình họ giữa 3 seed. Phải đạt ở ≥ 2/3 giá trị k. **G3(b), suy luận (lồng nhau):** baseline `score ~ C(k) + N_valid + (1|sample)`; extended `score ~ C(k) + N_valid + OED + (1|sample)`, chạy riêng với OED = OED_A và OED = OED_D. N_valid và OED được chuẩn hóa z. Fit bằng ML (không REML) để làm LRT. Hai p-value LRT hiệu chỉnh Holm (một họ, m = 2). **Đạt** khi ít nhất một descriptor có p_Holm < 0.01 **và** ΔR²_marginal (Nakagawa–Schielzeth) ≥ 0.05. **Cần cả G3(a) và G3(b).** VIF giữa k, N_valid và OED chỉ báo cáo, không phải tiêu chí |
| **G4 – Sanity sim→real** | Chuỗi xử lý có vỡ khi gặp dữ liệu thật không? | Trên 4 phantom train của KTC (đủ dữ liệu): điểm KTC trung bình của mạng ≥ điểm của baseline tuyến tính KTC (`main.py`: Tikhonov + Otsu) − 0.05. Chỉ là cổng an toàn, **không** dùng để tinh chỉnh |

**Quyết định cuối tuần:**
- **GO**: G1, G2, G3 đạt và G4 không thất bại → viết preregistration đầy đủ, sang giai đoạn 2.
- **PIVOT**: G1, G2 đạt nhưng G3 thất bại → H2 chết. Chuyển sang D1 (UQ) với cùng pipeline sim KTC, không mất phần việc đã làm.
- **STOP/DEBUG**: G1 hoặc G2 thất bại sau một vòng sửa → dừng và báo cáo.

Tuần 1 **không** dùng 21 phantom eval cho bất kỳ cổng nào.

---

