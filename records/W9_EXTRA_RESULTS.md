# Kết quả bổ sung 14/12/2026 (CHƯA đưa vào bản thảo)
Kế hoạch và nhật ký lỗi: `06_prereg/W9_EXTRA_PLAN.md`. Tất cả là hậu nghiệm. Khoảng trong ngoặc là 95 %.

1. Cực thu chung, KIT4 (script 63, `EAG_W9_kit4_sink/`). Giao thức kiểu KTC dựng bằng cộng chồng từ dữ liệu đo, xoay để cùng điện cực đổi vai.
   Thay đổi ảnh, cực thu trừ cực bơm thường: k=1 0.034 [0.030, 0.038]; k=2 0.076 [0.068, 0.083]; k=3 0.159 [0.147, 0.170].
   Sai số vị trí: k=1 0.06 mm [-0.16, 0.24]; k=2 0.24 [-0.28, 0.80]; k=3 3.6 [2.4, 5.0].
2. TV phi tuyến, KTC2023 (script 50, 51, 67; `EAG_W9_TV_dev/`, `EAG_W9_TV_eval/`, `EAG_W9_extra_summary/`).
   21 mức: TV 0.588, tuyến tính 0.491, mạng chính 0.557. 168 mặt nạ: TV 0.613, tuyến tính 0.523, mạng chính 0.554, gain perturbation 0.610.
   Mạng chính trừ TV: -0.030 [-0.117, 0.048]; -0.059 [-0.162, 0.030]. TV trừ tuyến tính: 0.097 [0.036, 0.159]; 0.090 [0.049, 0.140].
   Khoảng cách biên: mạng 9.3 mm, TV 15.2 mm (-5.9 [-8.7, -3.3]). Tâm: 12.4 và 15.3 mm (-2.9 [-6.2, 0.02]).
   BẮT BUỘC nêu nếu nộp: bài hiện viết phương pháp mạnh hơn "were not run".
3. Mạng 16 điện cực, ba seed, chỉ học mô phỏng (script 64, 65; `EAG_W9_net16_s42..44/`, `EAG_W9_net16_eval/`).
   Sai số đủ điện cực, mạng và một bước: bể nhóm 2.5 và 3.0 mm; KIT4 5.6 và 5.5; Deng 2.9 và 4.7.
   Mất 3 điện cực liền, gần trừ xa: 9.5 và 20.3; 4.4 và 7.7; 4.3 và 6.8 mm.
4. Tinh chỉnh trên 4 phantom (script 66; `EAG_W9_ft4/`). Mạng chính: mức 0.581 (+0.024 [0.005, 0.051]); mặt nạ 0.588 (+0.034 [0.016, 0.058]);
   trừ tuyến tính trên mặt nạ 0.065 [0.008, 0.116], còn 0.065 [0.004, 0.125] khi bỏ 7 phantom trùng vật. GA: không đổi đáng kể.

## E5. Voltage scale for the 16-electrode networks (scripts 69, 70; audited by the director 2026-12-15)
Per-channel mean/SD of the clean simulated training inputs (rows 0-49,999, lower-median centred log ratios), ddof 0, clip 8; scale SHA-256 82cde9e8...38dc, one file for all tanks. Networks retrained, seeds 42-44. Director checks: script 69 fits on simulation only; script 70 resets OUT after the script-61 exec; 60 old files unchanged (before = after); E5 and E3 numbers recomputed from errors.csv and match summary.csv / new_minus_old.csv.
- Input |z| (full mask): validation 0.63 (max 11.6, 0.02 % clipped); own 0.28 (4.2, 0); KIT4 0.70 (4.4, 0); Deng 1.59 (24.1, 1.16 %).
- Network minus one-step: full error own -0.54 [-1.03, 0.04], KIT4 0.06 [-0.58, 0.68], Deng -1.70 [-2.40, -0.97] mm. Near minus far: all 12 (k = 1-4, three tanks) negative with intervals excluding zero; k = 4: -13.58, -5.66, -3.40 mm. k = 4 block minus spread: -4.86, -2.84, -3.90 mm. Spearman k = 4: network lower by 0.03, 0.07, 0.10 (Deng interval excludes 0).
- E5 minus E3 (secondary): full error -0.04, -0.03, +0.12 mm (all intervals include 0). Near minus far changes within +/-0.4 mm; intervals exclude 0 for KIT4 k = 1, 2 (smaller) and Deng k = 3, 4 (larger). Not reported by the chatbot: Deng k = 4 block minus spread +0.23 [0.04, 0.43] mm.
- Conclusion: the voltage scale does not change any E3 conclusion. Per the E5 plan, the E5 networks are the reported version.
