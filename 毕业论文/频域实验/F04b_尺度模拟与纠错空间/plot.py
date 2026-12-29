"""Draw a vector figure of the native-B contrasts for the report."""
from html import escape


def plot(rows, output):
    data = {(r['arm'], r['mode'], r['k'], r['metric']):r for r in rows
            if r['simulation'] == 'native' and r['arm'] in ('B', 'highB')}
    navy, muted = '#112F47', '#496478'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1230 806" width="1230" height="806" role="img">',
             '<title>DRIVE 原图作为 B 时，两个干预相对均值的逐图配对差</title>',
             '<rect width="1230" height="806" fill="white"/>',
             '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x, y, s, size=16, color=navy, weight=400, align='start'):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>')

    def line(x, y, xx, yy, color, width=1):
        parts.append(f'<line x1="{x:.2f}" y1="{y}" x2="{xx:.2f}" y2="{yy}" stroke="{color}" '
                     f'stroke-width="{width}" stroke-linecap="round"/>')

    def point(x, y, color, arm):
        if arm == 'B':
            parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
        else:
            parts.append(f'<path d="M{x:.2f} {y-6}l6 6 -6 6 -6 -6Z" fill="{color}"/>')

    text(40, 40, 'F04b    /    DRIVE 开发集    ·    20 张原图', 16, muted, 600)
    text(40, 84, '原图作为 B 时，整张替换与仅换高频的差异', 29, navy, 700)
    text(40, 120, '相对双尺度均值 M 的变化（百分点）', 18, muted)
    arms = [('B', '#215B9B'), ('highB', '#B74D12')]
    for (arm, color), x, label in zip(arms, [740, 936], ['直接用 B', '只换入 B 的高频']):
        point(x, 112, color, arm)
        text(x+15, 119, label, 18, color, 600)
    panels = [('thin_dice', '细血管 Dice', -0.4, 1.0, [-.4, 0, .4, .8]),
              ('skel_precision', '骨架精确率', -3, 0.2, [-3, -2, -1, 0]),
              ('cl_dice', 'clDice', -1, .4, [-1, -.5, 0, .4])]
    for j, (metric, name, left, right, ticks) in enumerate(panels):
        x = 148 + 356*j

        def pos(value):
            if not left <= value <= right:
                raise ValueError(f'{metric} value outside plot: {value}')
            return x + 304*(value-left)/(right-left)

        text(x+152, 173, name, 19, navy, 600, 'middle')
        for mode, top, caption in [('fixed', 228, '固定阈值 0.5'), ('equal', 488, '匹配 M 的预测面积')]:
            if j == 0:
                text(40, top-16, caption, 17, muted, 600)
            for t in ticks:
                line(pos(t), top, pos(t), top+183, '#8398AA' if t == 0 else '#E2EAF0', 1.7 if t == 0 else 1)
                text(pos(t), top+205, f'{t:g}'.replace('-', '−'), 14, muted, align='middle')
            for i, k in enumerate([1.44, 1.96, 2.56]):
                center = top+32+60*i
                if j == 0:
                    text(40, center+5, f'k = {k:.2f}', 16, muted)
                for (arm, color), dy in zip(arms, [-9, 9]):
                    r = data[arm, mode, k, metric]
                    y = center+dy
                    line(pos(100*r['lo']), y, pos(100*r['hi']), y, color, 2)
                    point(pos(100*r['mean']), y, color, arm)
    line(40, 719, 1190, 719, '#CCD8E2')
    text(40, 751, '点为逐图配对均差，线为 95% 自举区间。各列刻度不同，深色竖线为零。', 16, muted)
    text(40, 780, '同一原图的三档倍率分开呈现。分频使用固定 2 px 高斯核，仅换高频是辅助对照。', 16, muted)
    parts.append('</g></svg>')
    output.write_text('\n'.join(parts)+'\n', encoding='utf-8')
