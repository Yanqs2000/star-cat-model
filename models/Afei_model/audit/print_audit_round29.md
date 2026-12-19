# CH_Afei_v2 3D-Print Structural Audit — Round 29 (PRINT AUDIT PASS)

- **Verdict:** **PRINT AUDIT PASS**
- **Primary Mesh Audited:** `models/Afei_model/exports/CH_Afei_110mm_OnePiece_Watertight.stl`
- **Roundtrip STL Clay Render:** `models/Afei_model/audit/round29_stl_roundtrip_clay.png`
- **Timestamp:** `2026-12-19T08:55:27Z`

## Gate Summary

| Gate | Check | Status | Key Measurements |
| :--- | :--- | :---: | :--- |
| **1** | Scale & Bounding Box | PASS | `Z=[0.0, 110.0] mm`, `W=61.6702 x D=53.7552 x H=110.0 mm` |
| **2** | Strict Watertight Manifold | PASS | `1080426 tris`, `non_man=0`, `bound=0`, `degen=0`, `self_intersections=0`, `slivers=2777 (aspect ratio > 50.0)`, `aspect max=4023.344, p99=15.627`, `shells=1`, `vol=100.257 cm^3 (~115.3 g)` |
| **3** | Free-Standing Balance & CoM | PASS | `CoM=[-0.0, -0.7134, 63.5747] mm`, `inside=True`, `min_tipping_margin=7.2025 mm` (req `>= 4.0 mm`) |
| **4** | Thickness, Cross-Sections & 3D Relief | PASS | `neck=17.943 mm (>=8.0)`, `ankles=(11.313, 11.313) mm (>=7.5)`, `tips_ok=True`, `crown_flame_peak=8.145 mm`, `rear_tail_upper=2.268 mm`, `rear_tail_lower=2.084 mm`, `relief(brow/lash/smile/cheek)=True/True/True/True` |
| **5** | Detachable Star Gift Base | PASS | `clearances=[0.200 mm (err 0.000), 0.200 mm (err 0.000)]` (req `0.15–0.28 mm`) |
| **Aux** | Multicolor Kit Integrity | PASS | `shells=20`, `non_man=0`, `bound=0` |
| **Aux** | `.blend` Scene Sheet/Scale Audit | PASS | `objects=28`, `open_sheet_violations=0` |

## All Structural & Printability Gates Passed!
