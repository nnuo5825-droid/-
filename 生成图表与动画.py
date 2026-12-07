"""绘制定距实验的配对图和同步回放。"""

import argparse
import csv
import json
import math
from bisect import bisect_right
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from 机械虫定距实验 import BODY_LENGTH, SEGMENT_HALF_LENGTH, SEGMENT_RADIUS


BACKGROUND_COLOR = '#f3f7fb'


TEXT_COLOR = '#16283e'


MUTED_COLOR = '#435873'


def find_chinese_font():
    for font_family in ('Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'SimHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK JP'):
        try:
            return Path(findfont(FontProperties(family=[font_family]), fallback_to_default=False))
        except ValueError:
            continue
    return None


def draw_segment(draw, x, y, angle, color, scale, is_head):
    dx = SEGMENT_HALF_LENGTH * math.cos(angle) * scale
    dy = SEGMENT_HALF_LENGTH * math.sin(angle) * scale
    radius = SEGMENT_RADIUS * scale
    endpoints = ((x - dx, y + dy), (x + dx, y - dy))
    draw.line(endpoints, fill=color, width=round(2 * radius))
    for point_x, point_y in endpoints:
        draw.ellipse((point_x - radius, point_y - radius, point_x + radius, point_y + radius), fill=color)
    if is_head:
        point_x, point_y = x + dx * 0.58, y - dy * 0.58
        draw.ellipse((point_x - 2, point_y - 2, point_x + 2, point_y + 2), fill='white')

GROUP_COLORS = ('#167c89', '#3c64ae', '#774697', '#bd592b')


def plot_results(output_dir, font_path):
    font = FontProperties(fname=font_path)
    with (output_dir / '48次实验成绩.csv').open(encoding='utf-8-sig', newline='') as file:
        result = list(csv.DictReader(file))
    summary = json.loads((output_dir / '结果汇总.json').read_text(encoding='utf-8'))
    group = summary['各档结果']
    group_positions = {float(row['扣分系数']): index for index, row in enumerate(group)}
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout='constrained', facecolor=BACKGROUND_COLOR)
    figure.suptitle('走到同一个终点，关节转得更少了吗？',
                  fontproperties=font, fontsize=17, color=TEXT_COLOR)
    for axis, metric, title in zip(axes, ('单位距离转角', '到达时间'),
                              ('每走一个体长的关节转角（弧度）', '到达终点的时间（秒）')):
        axis.set_facecolor(BACKGROUND_COLOR)
        by_seed = {}
        for row in result:
            if row['完赛'] == 'True':
                by_seed.setdefault(row['随机种子'], {})[group_positions[float(row['扣分系数'])]] = float(row[metric])
        for values in by_seed.values():
            series = [values.get(i, float('nan')) for i in range(len(group))]
            axis.plot(range(len(group)), series, 'o-', color='#93a8bf', linewidth=0.8, markersize=2.8, alpha=0.55)
        for i, (group_rows, color) in enumerate(zip(group, GROUP_COLORS)):
            average = group_rows[metric]['均值']
            if average is not None:
                axis.scatter(i, average, color=color, s=52, zorder=3, edgecolor='white', linewidth=0.8)
        axis.set_title(title, fontproperties=font, color=TEXT_COLOR, loc='left')
        axis.set_xlabel('转角扣分系数 λ（秒/弧度）', fontproperties=font, color=MUTED_COLOR)
        axis.set_xticks(range(len(group)), [f"{x['扣分系数']:g}" for x in group])
        axis.grid(axis='y', color='#dce5ee')
        axis.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    figure.supxlabel('细线连接同一批初始动作的结果，彩色圆点表示各档完赛成绩的均值。',
                  fontproperties=font, fontsize=9, color=MUTED_COLOR)
    figure.savefig(output_dir / '定距对照图.png', dpi=175)
    plt.close(figure)


def draw_replay(output_dir, font_path):
    replay = json.loads((output_dir / '动画回放.json').read_text(encoding='utf-8'))
    groups = replay['组别']
    start_x = 182
    fraction = 2.2
    finish_x = start_x + replay['终点距离'] * BODY_LENGTH * fraction
    title_font, label_font, small_font = [ImageFont.truetype(str(font_path), size) for size in (27, 17, 14)]
    frame_times = {group: [frame['时间'] for frame in entry['逐帧记录']] for group, entry in groups.items()}
    last_time = max(times[-1] for times in frame_times.values())
    images = []
    for frame_index in range(int(last_time * 15) + 2):
        time = frame_index / 15
        image = Image.new('RGB', (960, 584), BACKGROUND_COLOR)
        draw = ImageDraw.Draw(image)
        draw.text((28, 18), '同一个终点，四种评分规则', font=title_font, fill=TEXT_COLOR)
        draw.text((30, 57), f"初始动作批次 {replay['随机种子']}    终点距离 {replay['终点距离']} 个体长",
                  font=small_font, fill=MUTED_COLOR)
        draw.text((928, 23), f'{time:.2f} 秒', font=label_font, fill=TEXT_COLOR, anchor='ra')
        for index, (group, entry) in enumerate(groups.items()):
            times = frame_times[group]
            current_frame = entry['逐帧记录'][bisect_right(times, time) - 1]
            metrics = current_frame['测量结果']
            top, color = 90 + index * 114, GROUP_COLORS[index]
            ground = top + 94
            finished = entry['成绩']['到达时间'] is not None and time >= entry['成绩']['到达时间']
            if finished:
                status = f"完赛 {entry['成绩']['到达时间']:.2f} 秒"
            else:
                status = '未完赛' if time >= times[-1] else '试跑中'
            draw.rounded_rectangle((24, top, 936, top + 106), radius=12, fill='white')
            draw.text((43, top + 8), f'扣分系数 {float(group):g}   {status}', font=label_font, fill=color)
            draw.text((917, top + 9),
                      f"{metrics['净位移']:.2f} 体长    累计转角 {metrics['累计转角']:.2f} 弧度",
                      font=small_font, fill=MUTED_COLOR, anchor='ra')
            draw.line((41, ground, 917, ground), fill='#d4dfeb', width=2)
            draw.line((start_x, ground - 58, start_x, ground), fill='#c1cddd', width=1)
            draw.line((finish_x, ground - 59, finish_x, ground), fill='#788d9f', width=2)
            for segment_index, (x, y, angle) in reversed(list(enumerate(current_frame['虫体分段']))):
                draw_segment(draw, start_x + x * fraction, ground - y * fraction,
                              angle, color if segment_index < 2 else MUTED_COLOR, fraction, segment_index == 0)
        draw.text((29, 552), '虫身中心首次到达终点时停止计时和累计转角。', font=small_font, fill=MUTED_COLOR)
        images.append(image)
    images[-1].save(output_dir / '四组完赛图.png', optimize=True)
    images[0].save(output_dir / '四组定距赛跑.gif', save_all=True, append_images=images[1:],
                      duration=[67] * (len(images) - 1) + [1100], loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--结果目录', dest='results_dir', type=Path, default=Path(__file__).resolve().parents[1] / '复现输出')
    parser.add_argument('--字体', dest='font', type=Path)
    params = parser.parse_args()
    font_path = params.font or find_chinese_font()
    if font_path is None or not font_path.is_file():
        parser.error('找不到中文字体，请用 --字体 指定本机的字体文件')
    plot_results(params.results_dir, font_path)
    draw_replay(params.results_dir, font_path)


if __name__ == '__main__':
    main()
