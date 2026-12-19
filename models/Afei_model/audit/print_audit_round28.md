# CH_Afei_v2 3D-Print Structural Audit — Round 28 (PRINT AUDIT PASS)

- **Verdict:** **PRINT AUDIT PASS**
- **Primary Mesh Audited:** `models/Afei_model/exports/CH_Afei_110mm_OnePiece_Watertight.stl`
- **Roundtrip STL Clay Render:** `models/Afei_model/audit/round28_stl_roundtrip_clay.png`
- **Timestamp:** `2026-12-19T07:58:12Z`

## Gate Summary

| Gate | Check | Status | Key Measurements |
| :--- | :--- | :---: | :--- |
| **1** | Scale & Bounding Box | PASS | `Z=[0.0, 110.0] mm`, `W=63.4322 x D=55.291 x H=110.0 mm` |
| **2** | Strict Watertight Manifold | PASS | `1071240 tris`, `non_man=0`, `bound=0`, `degen=0`, `self_intersections=0`, `slivers=2691 (aspect ratio > 50.0)`, `aspect max=4938.285, p99=15.344`, `shells=1`, `vol=104.789 cm^3 (~120.51 g)` |
| **3** | Free-Standing Balance & CoM | PASS | `CoM=[-0.0, -0.6674, 64.1591] mm`, `inside=True`, `min_tipping_margin=6.9206 mm` (req `>= 4.0 mm`) |
| **4** | Thickness, Cross-Sections & 3D Relief | PASS | `neck=18.297 mm (>=8.0)`, `ankles=(10.888, 10.888) mm (>=7.5)`, `tips_ok=True`, `crown_flame_peak=8.437 mm`, `rear_tail_upper=2.274 mm`, `rear_tail_lower=2.113 mm`, `relief(brow/lash/smile/cheek)=True/True/True/True` |
| **5** | Detachable Star Gift Base | PASS | `clearances=[0.200 mm (err 0.000), 0.200 mm (err 0.000)]` (req `0.15–0.28 mm`) |
| **Aux** | Multicolor Kit Integrity | PASS | `shells=20`, `non_man=0`, `bound=0` |
| **Aux** | `.blend` Scene Sheet/Scale Audit | PASS | `objects=28`, `open_sheet_violations=0` |

## All Structural & Printability Gates Passed!
