# 阿飞 · 第 29 轮头身与肩颈复核

[本轮肩线与头身对照](../../../docs/gallery/afei-29.png) · [上一轮体型与掌形复核](gate_28_proportions_and_palms.md) · [打印复核](../audit/print_audit_round29.md)

## 本轮调整

| 尺寸 | 第 28 轮 | 第 29 轮 |
| --- | ---: | ---: |
| 全高 | 110 mm | 110 mm |
| 发冠顶端至下巴 | 63.36 mm | 61.60 mm |
| 头高占全高 | 57.6% | 56.0% |
| 含耳头宽 | 63.43 mm | 61.67 mm |
| 腰带宽度 | 27.59 mm | 28.63 mm |

头部整体等比缩小 2.78%。以发冠顶点所在高度为基准，核对两版求值后头部 20 个可见网格的对应顶点。相对预期缩放位置，各轴最大偏差小于 0.00003 mm。为保持整高，身体整体等比放大 3.77%，保留第 28 轮掌形、手势和腿鞋轮廓。

肩部单独修改了颈根到上臂的截面。收窄颈根，降低外肩，增加一道上臂过渡环。背带向内收，后片袖窿向下让出肩窝。正面、背面和斜侧角均复核了颈侧、肩峰和背带边缘。细分后的躯干和背带服各自均未检出非相邻三角面自交。

## 打印与复测

第 28 轮与第 29 轮星形底座 STL 逐字节一致。两枚插孔的中心仍为 (±10.0774, −4.1701) mm。上一轮的底座可以沿用。

两份人物 STL 均通过[指厚检查](../tests/verify_hand_sections.py)。两侧五指在指根至圆头基部路径前 85% 的最小采样弦长为 2.946 mm，出现在小指。手指末端、支撑拆除和底座插合仍待实物打样。

Blender 5.2.3 LTS 的严格打印检查通过。一体版的站立余量为 7.20 mm，人物和底座各自为封闭单壳，未检出开放边、退化面或非相邻面自交。一体版长宽比超过 50 的细长三角面有 2,777 个，尚未实物打印。

## 生成与检查

[可编辑母模](../CH_Afei_v2_master.blend)可直接在 Blender 中打开。要生成本轮的 STL，请在仓库副本的根目录执行以下命令。构建会重写副本里的母模和导出文件，已有手工修改请先另存。

以下命令适用于 macOS 上的 Blender 5.2.3 LTS，构建脚本使用 Metal。

```sh
cd models/Afei_model
B=/Applications/Blender.app/Contents/MacOS/Blender
"$B" -b --factory-startup --python-exit-code 1 -P build/build_all_and_export.py
"$B" -b --factory-startup --python-exit-code 1 -P tests/verify_hand_sections.py
"$B" -b --factory-startup --python-exit-code 1 -P tests/verify_3d_print.py -- --export-dir "$PWD/exports" --out-dir "$PWD/exports/audit" --round 29 --samples 24 --strict-exit
```

一体式打印文件为 `exports/CH_Afei_110mm_OnePiece_Watertight.stl`，单位为毫米。带插孔人物和星形底座在 `exports/CH_Afei_110mm_Pegged_With_StarBase/`。如需检查各角度的轮廓，在同一目录运行 `"$B" -b --factory-startup --python-exit-code 1 -P build/render_sheets.py -- gate29`，渲染图会写入 `renders/gate29/`。
