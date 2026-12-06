import pathlib

p = pathlib.Path('tools/make_fig2.py')
s = p.read_text(encoding='utf-8')

pairs = [
    # ---- panel (a) stage boxes ----
    ('        rect(96, 26, 74, 58, ROSE_TINT, RED, 2.5, 0.6)\n'
     '        txt(133, 33.5, "3D prototype tensor", 6.8, True, "middle", RED_DEEP)\n'
     '        iso_cube(114, 47, 12.5, 6.5, 3.6, RED, "#F7E0DD", "#F2D4D0")',
     '        rect(105, 26, 74, 58, ROSE_TINT, RED, 2.5, 0.6)\n'
     '        txt(142, 33.5, "3D prototype tensor", 6.8, True, "middle", RED_DEEP)\n'
     '        iso_cube(123, 47, 12.5, 6.5, 3.6, RED, "#F7E0DD", "#F2D4D0")'),
    ('        rect(134, 43, 25, 7, WHITE, RED, 1, 0.4)\n'
     '        rect(135, 44, 21.5, 5, RED, RED, 0.4, 0.4)\n'
     '        line(159, 41.5, 159, 51.5, RED_DEEP, 0.9)\n'
     '        path("M156.4 40.2 l2.2 2.2 M158.6 40.2 l-2.2 2.2", RED_DEEP, 0.4)',
     '        rect(143, 43, 25, 7, WHITE, RED, 1, 0.4)\n'
     '        rect(144, 44, 21.5, 5, RED, RED, 0.4, 0.4)\n'
     '        line(168, 41.5, 168, 51.5, RED_DEEP, 0.9)\n'
     '        path("M165.4 40.2 l2.2 2.2 M167.6 40.2 l-2.2 2.2", RED_DEEP, 0.4)'),
    ('        txt(133, 66, "O(N·C·D) alloc", 6.8)\n'
     '        txt(133, 76.5, "19.61 GiB · OOM", 7.4, True, "middle", RED_DEEP)',
     '        txt(142, 66, "O(N·C·D) alloc", 6.8)\n'
     '        txt(142, 76.5, "19.61 GiB · OOM", 7.4, True, "middle", RED_DEEP)'),
    ('line(78, 55, 93.5, 55, SLATE, 0.9, arrow="arrow")\n        txt(86, 51.2, "expand", 6.8)',
     'line(78, 55, 102, 55, SLATE, 0.9, arrow="arrow")\n        txt(91.5, 51.2, "expand", 6.8)'),
    ('path("M178 49 H224 L242 55.5 L224 62 H178 Q172 62 172 55.5 Q172 49 178 49 Z", RED, 0.4, RED)',
     'path("M187 49 H232 L250 55.5 L232 62 H187 Q181 62 181 55.5 Q181 49 187 49 Z", RED, 0.4, RED)'),
    ('<polygon points="236,51.5 244,55.5 236,59.5" fill="{RED}"/>',
     '<polygon points="243,51.5 251,55.5 243,59.5" fill="{RED}"/>'),
    ('txt(200, 58.2, "PCIe bus"', 'txt(207, 58.2, "PCIe bus"'),
    ('txt(200, 46, "D2H dump"', 'txt(207, 46, "D2H dump"'),
    # ---- stage 3 ----
    ('        rect(244, 26, 74, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)\n'
     '        txt(281, 33.5, "Host PCIe readback", 6.8, True, "middle", RED_DEEP)\n'
     '        dram_stick(254, 40)\n'
     '        txt(310, 49.5, "...", 6.8, True, "middle", RED_DEEP)\n'
     '        txt(281, 66, "256-D feature dump", 6.8)\n'
     '        txt(281, 76.5, "336.3 GB (SC++)", 7.4, True, "middle", RED_DEEP)',
     '        rect(250, 26, 74, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)\n'
     '        txt(287, 33.5, "Host PCIe readback", 6.8, True, "middle", RED_DEEP)\n'
     '        dram_stick(260, 40)\n'
     '        txt(316, 49.5, "...", 6.8, True, "middle", RED_DEEP)\n'
     '        txt(287, 66, "256-D feature dump", 6.8)\n'
     '        txt(287, 76.5, "336.3 GB (SC++)", 7.4, True, "middle", RED_DEEP)'),
    # ---- stage 4 ----
    ('        rect(342, 26, 70, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)\n'
     '        txt(377, 33.5, "Offline SGCA head", 6.8, True, "middle", RED_DEEP)\n'
     '        hourglass(356, 37, 16, 21)\n'
     '        x_badge(386, 44, 5.0)\n'
     '        txt(377, 66, "99.20 s (10 rooms)", 6.8)\n'
     '        txt(377, 76.5, "0/312 @ 4 GiB", 7.4, True, "middle", RED_DEEP)',
     '        rect(351, 26, 70, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)\n'
     '        txt(386, 33.5, "Offline SGCA head", 6.8, True, "middle", RED_DEEP)\n'
     '        hourglass(365, 37, 16, 21)\n'
     '        x_badge(395, 44, 5.0)\n'
     '        txt(386, 66, "99.20 s (10 rooms)", 6.8)\n'
     '        txt(386, 76.5, "0/312 @ 4 GiB", 7.4, True, "middle", RED_DEEP)'),
    ('line(318, 55, 340.5, 55, SLATE, 0.9, arrow="arrow")\n        txt(330, 51.2, "2nd pass", 6.8)',
     'line(324, 55, 348, 55, SLATE, 0.9, arrow="arrow")\n        txt(337.5, 51.2, "2nd pass", 6.8)'),
    # ---- panel (b) folding box 103..165 ----
    ('rect(101, 120, 64, 48, TERRA_TINT, TERRA, 2.5, 0.6)', 'rect(103, 120, 62, 48, TERRA_TINT, TERRA, 2.5, 0.6)'),
    ('txt(133, 127, "Algebraic folding"', 'txt(134, 127, "Algebraic folding"'),
    ('iso_cube(110, 137', 'iso_cube(111, 137'),
    ('txt(133, 156, "W_fold (D×C)"', 'txt(134, 156, "W_fold (D×C)"'),
    ('txt(133, 164.5, "ΔHM = -5.1e-6 pp"', 'txt(134, 164.5, "ΔHM = -5.1e-6 pp"'),
    ('line(78, 144, 93.5, 144, SLATE, 0.9, arrow="arrow")\n        txt(86, 140.2, "stream", 6.8)',
     'line(78, 144, 100, 144, SLATE, 0.9, arrow="arrow")\n        txt(90.5, 140.2, "stream", 6.8)'),
    # ---- panel (b) gemm box 199..273 ----
    ('rect(186, 120, 74, 48, TERRA_TINT, TERRA, 2.5, 0.6)', 'rect(199, 120, 74, 48, TERRA_TINT, TERRA, 2.5, 0.6)'),
    ('txt(223, 127, "In-flight dual GEMM"', 'txt(236, 127, "In-flight dual GEMM"'),
    ('rect(191, 135, 12, 5, "#8FB8E6", "#6E93B5", 0.8, 0.4)', 'rect(204, 135, 12, 5, "#8FB8E6", "#6E93B5", 0.8, 0.4)'),
    ('path("M203 137.5 H207 M207 137.5 V131.5 H210 M207 137.5 V146.5 H210", SLATE, 0.4)',
     'path("M216 137.5 H220 M220 137.5 V131.5 H223 M220 137.5 V146.5 H223", SLATE, 0.4)'),
    ('rect(210, 127.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)', 'rect(223, 127.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)'),
    ('txt(223, 133.2, "src"', 'txt(236, 133.2, "src"'),
    ('rect(210, 142.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)', 'rect(223, 142.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)'),
    ('txt(223, 148.2, "fed"', 'txt(236, 148.2, "fed"'),
    ('line(236, 131.5, 240.2, 131.5, SLATE, 0.4)', 'line(249, 131.5, 253.2, 131.5, SLATE, 0.4)'),
    ('line(236, 146.5, 240.2, 146.5, SLATE, 0.4)', 'line(249, 146.5, 253.2, 146.5, SLATE, 0.4)'),
    ('rect(240.5, 129.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)', 'rect(253.5, 129.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)'),
    ('rect(240.5, 144.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)', 'rect(253.5, 144.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)'),
    ('txt(223, 156, "O(B·C) on GPU"', 'txt(236, 156, "O(B·C) on GPU"'),
    ('txt(223, 164.5, "1.67 GiB | 0 GB host"', 'txt(236, 164.5, "1.67 GiB | 0 GB host"'),
    ('line(164, 144, 183.5, 144, SLATE, 0.9, arrow="arrow")\n        txt(173.5, 140.2, "2D GEMM", 6.8)',
     'line(165, 144, 196, 144, SLATE, 0.9, arrow="arrow")\n        txt(182, 140.2, "2D GEMM", 6.8)'),
    # ---- drop divider + chip; fold PCIe note into the boundary pill ----
    ('    line(292, 111, 292, 129, "#46566B", 0.6, "3 2.2")\n'
     '    line(292, 154.5, 292, 171, "#46566B", 0.6, "3 2.2")\n'
     '    rect(255, 142.6, 41, 9.6, WHITE, "#7FA3C0", 2.0, 0.4)\n'
     '    txt(275.5, 149.6, "PCIe: 0 GB", 6.8, True, "middle", STEEL)\n', ''),
    ('rect(95, 106.8, 94, 9.4, STEEL, STEEL, 2, 0.4)', 'rect(74, 106.8, 136, 9.4, STEEL, STEEL, 2, 0.4)'),
    ('txt(142, 113.6, "On-GPU in-flight boundary"', 'txt(142, 113.6, "On-GPU in-flight boundary  ·  0 GB PCIe"'),
    ('line(260, 138.5, 295, 138.5, STEEL, 0.5, arrow="arrow-steel")', 'line(273, 138.5, 295, 138.5, STEEL, 0.5, arrow="arrow-steel")'),
    ('txt(275, 132, "fuse", 6.8)', 'txt(284, 132, "fuse", 6.8)'),
]
n = 0
for a, b in pairs:
    if a in s:
        s = s.replace(a, b)
        n += 1
    else:
        print('MISS:', a.splitlines()[0][:70])
s = s.replace('put(f\'<circle cx="{f(266 + i * 8)}"', 'put(f\'<circle cx="{f(280 + i * 6)}"')
p.write_text(s, encoding='utf-8')
print('applied', n, 'of', len(pairs))
