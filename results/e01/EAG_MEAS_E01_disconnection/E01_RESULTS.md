# E-01: physical disconnection versus channel removal (post hoc, descriptive)
Script 75, plan 06_prereg/E01_PHYSICAL_DISCONNECTION_PLAN.md. Sources: pairs.csv, errors.csv, channels.csv, empty_tank.csv.

## Setup
Tank radius 80 mm, 16 rod electrodes (2 mm diameter, 60 mm long), physiological saline just covering the object, copper or 3-D-printed plastic cylinder (20 mm diameter, 30 mm high; the plan calls the plastic one acrylic). System designed by the authors, 300 mV peak to peak, transimpedance 1 kOhm. The forward model used 10 mm wide electrodes, as for the 2023 recordings.

## Session S1 (22 Dec, two electrodes off, 40-60 kHz, 8 pairs), primary
Localization error in mm, emulated / physical. Network = mean of three seeds.
| Object | Lost | All el., linearized | Linearized | All el., network | Network |
|---|---|---|---|---|---|
| Copper 65 mm | 4, 5 | 2.1 | 87.9 / 58.1 | 0.5 | 8.0 / 9.6 |
| Copper 45 mm | 4, 5 | 1.1 | 2.4 / 3.0 | 1.0 | 4.5 / 5.2 |
| Plastic 65 mm | 4, 5 | 1.6 | 91.1 / 80.4 | 1.7 | 3.5 / 3.9 |
| Plastic 45 mm | 4, 5 | 1.0 | 1.1 / 2.5 | 0.8 | 1.1 / 2.3 |
| Copper 65 mm | 12, 13 | 2.1 | 2.2 / 2.7 | 0.5 | 0.6 / 0.9 |
| Copper 45 mm | 12, 13 | 1.1 | 1.3 / 1.0 | 1.0 | 1.5 / 1.1 |
| Plastic 65 mm | 12, 13 | 1.6 | 1.7 / 1.8 | 1.7 | 1.6 / 1.5 |
| Plastic 45 mm | 12, 13 | 1.0 | 1.2 / 0.8 | 0.8 | 1.0 / 1.4 |
- Same outcome (inside / outside the 10 mm cylinder): linearized 8 of 8, network 7 of 8. The exception is copper at 65 mm, where the seeds lie around the limit (emulated 6.9-8.9, physical 8.5-10.3 mm).
- Where both estimates lie inside the cylinder, they differ by at most 1.4 mm (linearized) and 1.3 mm (network).
- Retained channels: median difference between physical and emulated log ratios 0.56-1.31% in seven pairs and 1.59% in the pair recorded 2.4 h after its reference (plastic 45 mm). Repeat of copper at 45 mm with all electrodes: 0.66%.
- Empty tank, right after disconnecting 4 and 5: retained channels next to the lost electrodes changed by 1.24% (median), others by 0.50%. Forward model without electrode shunting: 1.12% and 0.17%. The channel-wise correlation is weak (0.48 overall, 0.19 among the neighbours), and the change in B3 is not localized (1.00% / 1.17%), i.e. drift is of the same size. Drift with all electrodes over 1.8 h: about 1.5-1.9%.

## Session S2 (19-22 Dec, three electrodes off; one case with four), secondary, 18 pairs, 24 objects
- Same outcome: linearized 21 of 24, network 22 of 24. All 11 distant objects agree with both methods; near objects 10 and 11 of 13. Two of the three linearized disagreements are the two objects of the single case with 1, 5, 9, 13 off (48 channels left).
- Near objects, linearized: mean error 3.0 (all electrodes), 25.8 (emulated), 22.4 mm (physical). Distant: 3.5, 3.5, 2.5 mm.
- Near objects, network: 1.7, 14.7, 12.9 mm. Distant: 2.0, 1.9, 1.5 mm.
- The two recordings of a pair and the empty frame often come from different days, so channel differences (0.6-3.4%) include changes of the water.

## What this supports, and what it does not
Supports: in this tank and device, channel removal reproduced the physical disconnection in the outcome that the paper reports (object lost next to missing electrodes near the wall, unchanged at a distance), and the voltages of the retained channels moved by about as much as between repeats.
Does not support: a statement of equivalence (4 arrangements, single sweeps); equality of errors once the object is lost (30 mm apart); electrodes that detach partly or intermittently; other devices.

## Limitations to state
Known lost set; one tank; one sweep per S1 recording; one S1 recording 2.4 h after its reference; no repeated disconnection; quick-look results seen before the plan; recordings excluded for amplifier saturation (four) or suspected exchanged leads (one empty frame and two arrangements), see plan. Saline conductivity not recorded.
