"""机械虫定距实验。运行本文件会在“复现输出”中生成实验成绩和回放数据。

首次运行前，在终端执行：
    python -m pip install pymunk==7.2.0 matplotlib==3.10.8 Pillow==13.0.0
"""

import argparse
import csv
import json
import math
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import pymunk


BODY_LENGTH = 144.0


DT = 1 / 120


SIM_DURATION = 8


JOINT_LIMIT = 1.15


SEGMENT_HALF_LENGTH = 16


SEGMENT_RADIUS = 8


@dataclass(frozen=True)
class Gait:
    front_amplitude: float
    rear_amplitude: float
    frequency: float
    phase: float


@dataclass(frozen=True)
class Metrics:
    distance: float
    total_rotation: float


@dataclass(frozen=True)
class ReplayFrame:
    time: float
    segments: tuple[tuple[float, float, float], ...]
    metrics: Metrics


def build_worm():
    space = pymunk.Space()
    space.gravity = (0, -900)
    space.iterations = 16
    space.damping = 0.95
    ground = pymunk.Segment(space.static_body, (-10000, 0), (10000, 0), 1)
    ground.friction = 1.0
    space.add(ground)

    bodies = []
    # 两端抓地，中段较滑。四档扣分采用完全相同的材料。
    for index, friction in enumerate((0.88, 0.35, 0.88)):
        endpoints = (-SEGMENT_HALF_LENGTH, 0), (SEGMENT_HALF_LENGTH, 0)
        moment = pymunk.moment_for_segment(1, *endpoints, SEGMENT_RADIUS)
        body = pymunk.Body(1, moment)
        body.position = (48 * (1 - index), SEGMENT_RADIUS + 1)
        segments = pymunk.Segment(body, *endpoints, SEGMENT_RADIUS)
        segments.friction = friction
        segments.filter = pymunk.ShapeFilter(group=1)
        space.add(body, segments)
        bodies.append(body)

    motors = []
    for head, tail in zip(bodies, bodies[1:]):
        pivot = pymunk.PivotJoint(head, tail, (-24, 0), (24, 0))
        joint_limit = pymunk.RotaryLimitJoint(head, tail, -JOINT_LIMIT, JOINT_LIMIT)
        motor = pymunk.SimpleMotor(head, tail, 0)
        motor.max_force = 30_000
        space.add(pivot, joint_limit, motor)
        motors.append(motor)
    return space, bodies, motors


@dataclass(frozen=True)
class RaceResult:
    finish_time: float | None
    furthest_distance: float
    total_rotation: float


def simulate_gait(gait: Gait, distance_goal, time_limit, record_replay=False):
    space, bodies, motors = build_worm()
    head, middle, tail = bodies
    start_x = (head.position.x + middle.position.x + tail.position.x) / 3
    previous_front_angle = previous_rear_angle = total_rotation = 0.0
    frames = []
    step_count = round(time_limit / DT)
    furthest_distance = previous_distance = 0.0

    def distance():
        current_x = (head.position.x + middle.position.x + tail.position.x) / 3
        return (current_x - start_x) / BODY_LENGTH

    def record_frame(time):
        segments = tuple((body.position.x, body.position.y, body.angle) for body in bodies)
        frames.append(ReplayFrame(time, segments, Metrics(distance(), total_rotation)))

    if record_replay:
        record_frame(0)
    for step in range(1, step_count + 1):
        time = (step - 1) * DT
        cycle_angle = math.tau * gait.frequency * time
        ramp = min(1.0, time / 0.35)
        front_target = ramp * gait.front_amplitude * math.sin(cycle_angle)
        rear_target = ramp * gait.rear_amplitude * math.sin(cycle_angle + gait.phase)
        # SimpleMotor 的 rate 为前一刚体角速度减后一刚体角速度。
        motors[0].rate = max(-14, min(14, 16 * (previous_front_angle - front_target)))
        motors[1].rate = max(-14, min(14, 16 * (previous_rear_angle - rear_target)))

        space.step(DT)
        front_angle = middle.angle - head.angle
        rear_angle = tail.angle - middle.angle
        step_rotation = abs(front_angle - previous_front_angle) + abs(rear_angle - previous_rear_angle)
        current_distance = distance()
        furthest_distance = max(furthest_distance, current_distance)
        if current_distance >= distance_goal:
            # 在跨过终点的一步内插值，统一按第一次达到目标距离计量。
            fraction = (distance_goal - previous_distance) / (current_distance - previous_distance)
            finish_time = (step - 1 + fraction) * DT
            rotation = total_rotation + fraction * step_rotation
            if record_replay:
                record_frame(step * DT)
                body_poses = frames[-1].segments
                offset = (current_distance - distance_goal) * BODY_LENGTH
                segments = tuple((x - offset, y, angle) for x, y, angle in body_poses)
                frames[-1] = ReplayFrame(finish_time, segments, Metrics(distance_goal, rotation))
            return RaceResult(finish_time, distance_goal, rotation), frames
        previous_distance = current_distance
        total_rotation += step_rotation
        previous_front_angle, previous_rear_angle = front_angle, rear_angle
        if record_replay and step % 8 == 0:
            record_frame(step * DT)

    return RaceResult(None, furthest_distance, total_rotation), frames


GENE_BOUNDS = ((0.0, 1.05), (0.0, 1.05), (0.35, 2.25), (0.0, math.tau))


MUTATION_SCALE = (0.14, 0.14, 0.22, 0.45)


def random_gait(rng):
    return Gait(*(rng.uniform(lower, upper) for lower, upper in GENE_BOUNDS))


def breed_gait(rng, first_parent, second_parent):
    genes = []
    for index, (first_gene, second_gene, sigma) in enumerate(
        zip(astuple(first_parent), astuple(second_parent), MUTATION_SCALE)
    ):
        value = rng.choice((first_gene, second_gene))
        if rng.random() < 0.45:
            value += rng.gauss(0, sigma)
        lower_bound, upper_bound = GENE_BOUNDS[index]
        if index == 3:
            value %= math.tau
        else:
            value = min(upper_bound, max(lower_bound, value))
        genes.append(value)
    return Gait(*genes)


def write_csv(path, rows, fieldnames=None):
    with path.open('w', encoding='utf-8-sig', newline='') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames if fieldnames is not None else list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def build_summary_rows(summary):
    table_rows = []
    baseline_mean = summary['各档结果'][0]['单位距离转角']['均值']
    for group in summary['各档结果']:
        rotation = group['单位距离转角']['均值']
        time = group['到达时间']['均值']
        table_rows.append({
            '扣分系数（秒/弧度）': f"{group['扣分系数']:g}",
            '完赛次数': f"{group['完赛次数']}/{group['实验次数']}",
            '平均单位距离转角（弧度/体长）': f'{rotation:.2f}' if rotation is not None else '',
            '平均完赛时间（秒）': f'{time:.3f}' if time is not None else '',
            '相对基线的平均转角降幅': (
                f'{1 - rotation / baseline_mean:.2%}'
                if rotation is not None and baseline_mean not in (None, 0) else ''
            ),
            '配对中转角低于基线的次数': (
                f"{group['转角下降配对数']}/{group['可比较配对数']}" if group['扣分系数'] else '基线'
            ),
        })
    return table_rows


TARGET_DISTANCE = 1.5


PENALTIES = (0.0, 0.025, 0.075, 0.225)


SEEDS = (11, 23, 37, 41, 53, 67, 79, 97, 101, 113, 127, 139)


DATA_FIELDS = {
    'front_amplitude': '前关节振幅',
    'rear_amplitude': '后关节振幅',
    'frequency': '摆动频率',
    'phase': '相位差',
    'finish_time': '到达时间',
    'furthest_distance': '最远进度',
    'total_rotation': '累计转角',
    'distance': '净位移',
    'time': '时间',
    'segments': '虫体分段',
    'metrics': '测量结果',
}


def to_data_row(record):
    # 代码使用英文命名，导出的表头和回放字段沿用中文。
    def translate(fields):
        return {
            DATA_FIELDS[key]: translate(value) if isinstance(value, dict) else value
            for key, value in fields.items()
        }

    return translate(asdict(record))


def rank_key(result: RaceResult, penalty):
    """先比能否完赛，再在完赛动作中比较时间与关节转角。"""
    if result.finish_time is None:
        return (1, -result.furthest_distance)
    return (0, result.finish_time + penalty * result.total_rotation)


def train_group(seed, coefficient, initial_population, generations, cache):
    population = list(initial_population)
    rng = random.Random(seed + 2000)
    elite_count = max(2, len(initial_population) // 5)
    history = []
    for generation in range(generations + 1):
        for gait in population:
            if gait not in cache:
                cache[gait] = simulate_gait(gait, TARGET_DISTANCE, SIM_DURATION)[0]
        population.sort(key=lambda gait: rank_key(cache[gait], coefficient))
        best_gait = population[0]
        result = cache[best_gait]
        finished = result.finish_time is not None
        history.append({
            '随机种子': seed, '扣分系数': coefficient, '代数': generation,
            '本代完赛个体数': sum(cache[candidate].finish_time is not None for candidate in population),
            '完赛': finished, **to_data_row(result),
            '单位距离转角': result.total_rotation / TARGET_DISTANCE if finished else None,
            '评分代价': rank_key(result, coefficient)[1] if finished else None,
            **to_data_row(best_gait),
        })
        if generation < generations:
            elites = population[:elite_count]
            population = elites + [
                breed_gait(rng, *rng.sample(elites, 2))
                for _ in range(len(initial_population) - elite_count)
            ]
    return history


def run_seed(job):
    seed, population_size, generations = job
    rng = random.Random(seed)
    initial_population = [random_gait(rng) for _ in range(population_size)]
    cache = {}
    return [train_group(seed, coefficient, initial_population, generations, cache) for coefficient in PENALTIES]


def summarize(values):
    if not values:
        return {'均值': None, '样本标准差': None}
    return {'均值': mean(values), '样本标准差': stdev(values) if len(values) > 1 else None}


def write_replay(output_dir, final_results, replay_seed):
    replay = {'随机种子': replay_seed, '终点距离': TARGET_DISTANCE, '组别': {}}
    for row in final_results:
        if row['随机种子'] != replay_seed:
            continue
        params = Gait(*(row[DATA_FIELDS[field]] for field in Gait.__dataclass_fields__))
        result, frames = simulate_gait(params, TARGET_DISTANCE, SIM_DURATION, record_replay=True)
        assert result.finish_time == row['到达时间']
        assert result.total_rotation == row['累计转角']
        replay['组别'][str(row['扣分系数'])] = {
            '步态参数': to_data_row(params), '成绩': to_data_row(result), '逐帧记录': [to_data_row(frame) for frame in frames],
        }
    (output_dir / '动画回放.json').write_text(
        json.dumps(replay, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--种群大小', dest='population_size', type=int, default=30)
    parser.add_argument('--进化代数', dest='generations', type=int, default=40)
    parser.add_argument('--工作进程数', dest='workers', type=int, default=1)
    parser.add_argument('--种子列表', dest='seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--输出目录', dest='output_dir', type=Path, default=Path(__file__).resolve().parents[1] / '复现输出')
    params = parser.parse_args()
    if params.population_size < 4 or params.generations < 1 or params.workers < 1:
        parser.error('至少需要 4 个个体、1 代和 1 个进程')
    if len(set(params.seeds)) != len(params.seeds):
        parser.error('随机种子不能重复')
    output_dir = params.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, params.population_size, params.generations) for seed in params.seeds]
    final_results = []
    with ProcessPoolExecutor(max_workers=params.workers) as pool:
        for seed, group_histories in zip(params.seeds, pool.map(run_seed, jobs)):
            for group_history in group_histories:
                final_results.append(group_history[-1])
            print(f'已完成随机种子 {seed}', flush=True)

    write_csv(output_dir / '48次实验成绩.csv', final_results)
    summary = {
        '配置': {'目标距离': TARGET_DISTANCE, '限时': SIM_DURATION, '物理步长': DT,
                 '仿真体长': BODY_LENGTH, '扣分档位': PENALTIES, '种子列表': params.seeds,
                 '种群大小': params.population_size, '进化代数': params.generations,
                 'Python': platform.python_version(), 'Pymunk': version('pymunk')},
        '各档结果': [],
    }
    baseline = {row['随机种子']: row for row in final_results if row['扣分系数'] == 0 and row['完赛']}
    for coefficient in PENALTIES:
        group_rows = [row for row in final_results if row['扣分系数'] == coefficient and row['完赛']]
        pairs = []
        for row in group_rows:
            seed = row['随机种子']
            if seed not in baseline:
                continue
            pairs.append({
                '随机种子': seed, '扣分系数': coefficient,
                '单位距离转角变化': row['单位距离转角'] - baseline[seed]['单位距离转角'],
                '到达时间变化': row['到达时间'] - baseline[seed]['到达时间'],
            })
        summary['各档结果'].append({
            '扣分系数': coefficient, '完赛次数': len(group_rows), '实验次数': len(params.seeds),
            '单位距离转角': summarize([row['单位距离转角'] for row in group_rows]),
            '到达时间': summarize([row['到达时间'] for row in group_rows]),
            '可比较配对数': len(pairs),
            '转角下降配对数': sum(row['单位距离转角变化'] < 0 for row in pairs),
            '单位距离转角平均变化': mean(row['单位距离转角变化'] for row in pairs) if pairs else None,
            '到达时间平均变化': mean(row['到达时间变化'] for row in pairs) if pairs else None,
        })
    write_csv(output_dir / '四档结果一览.csv', build_summary_rows(summary))
    (output_dir / '结果汇总.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_replay(output_dir, final_results, params.seeds[0])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
