"""T字交差点をOSMマップから抽出してシミュレーション"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad.visualization.draw_params import MPDrawParams
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.trajectory import Trajectory
from commonroad.scenario.state import InitialState, KSState
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.geometry.shape import Rectangle


def load_scenario(scenario_path: str):
    """シナリオを読み込む"""
    scenario, _ = CommonRoadFileReader(scenario_path).open()
    return scenario


def find_t_intersections(scenario):
    """T字交差点（3方向の交差点）を探す"""
    t_intersections = []

    for intersection in scenario.lanelet_network.intersections:
        # 交差点に接続するincoming要素の数をカウント
        num_incomings = len(intersection.incomings)

        if num_incomings == 3:  # T字交差点
            # 交差点の中心位置を計算
            center_positions = []
            for incoming in intersection.incomings:
                for lanelet_id in incoming.incoming_lanelets:
                    lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
                    if lanelet:
                        center_positions.append(lanelet.center_vertices[-1])

            if center_positions:
                center = np.mean(center_positions, axis=0)
                t_intersections.append({
                    'intersection': intersection,
                    'center': center,
                    'num_incomings': num_incomings
                })

    return t_intersections


def get_intersection_lanelets(scenario, intersection):
    """交差点に関連するレーンレットIDを取得"""
    lanelet_ids = set()

    for incoming in intersection.incomings:
        # 進入レーンレット
        for lid in incoming.incoming_lanelets:
            lanelet_ids.add(lid)
        # 後続レーンレット
        if incoming.successors_right:
            lanelet_ids.update(incoming.successors_right)
        if incoming.successors_left:
            lanelet_ids.update(incoming.successors_left)
        if incoming.successors_straight:
            lanelet_ids.update(incoming.successors_straight)

    return lanelet_ids


def create_path_through_intersection(scenario, intersection, route_type='straight'):
    """交差点を通過するパスを作成"""
    paths = []

    for incoming in intersection.incomings:
        for incoming_id in incoming.incoming_lanelets:
            incoming_lanelet = scenario.lanelet_network.find_lanelet_by_id(incoming_id)
            if not incoming_lanelet:
                continue

            # 後続レーンレットを選択
            successors = []
            if route_type == 'straight' and incoming.successors_straight:
                successors = list(incoming.successors_straight)
            elif route_type == 'left' and incoming.successors_left:
                successors = list(incoming.successors_left)
            elif route_type == 'right' and incoming.successors_right:
                successors = list(incoming.successors_right)
            else:
                # いずれかの後続を選択
                if incoming.successors_straight:
                    successors = list(incoming.successors_straight)
                elif incoming.successors_left:
                    successors = list(incoming.successors_left)
                elif incoming.successors_right:
                    successors = list(incoming.successors_right)

            for succ_id in successors:
                succ_lanelet = scenario.lanelet_network.find_lanelet_by_id(succ_id)
                if not succ_lanelet:
                    continue

                # 進入レーンの前方を探す
                pre_path = list(incoming_lanelet.center_vertices)
                current = incoming_lanelet
                for _ in range(3):  # 最大3つ前まで
                    if current.predecessor:
                        pred_id = current.predecessor[0]
                        pred = scenario.lanelet_network.find_lanelet_by_id(pred_id)
                        if pred:
                            pre_path = list(pred.center_vertices[:-1]) + pre_path
                            current = pred
                        else:
                            break
                    else:
                        break

                # 退出レーンの後方を探す
                post_path = list(succ_lanelet.center_vertices)
                current = succ_lanelet
                for _ in range(3):  # 最大3つ後まで
                    if current.successor:
                        next_id = current.successor[0]
                        next_l = scenario.lanelet_network.find_lanelet_by_id(next_id)
                        if next_l:
                            post_path = post_path + list(next_l.center_vertices[1:])
                            current = next_l
                        else:
                            break
                    else:
                        break

                # パスを結合
                full_path = np.array(pre_path + post_path[1:])
                if len(full_path) >= 10:
                    paths.append(full_path)

    return paths


def interpolate_path(path: np.ndarray, num_points: int) -> np.ndarray:
    """パスを等間隔に補間"""
    diffs = np.diff(path, axis=0)
    distances = np.sqrt((diffs ** 2).sum(axis=1))
    cumulative = np.concatenate([[0], np.cumsum(distances)])
    total_length = cumulative[-1]

    if total_length < 1:
        return path

    target_distances = np.linspace(0, total_length, num_points)
    x_interp = np.interp(target_distances, cumulative, path[:, 0])
    y_interp = np.interp(target_distances, cumulative, path[:, 1])

    return np.column_stack([x_interp, y_interp])


def create_vehicle(vehicle_id: int, path: np.ndarray, start_time: int, velocity: float, dt: float = 0.1):
    """車両を作成"""
    diffs = np.diff(path, axis=0)
    distances = np.sqrt((diffs ** 2).sum(axis=1))
    total_length = distances.sum()

    travel_time = total_length / velocity
    num_steps = max(int(travel_time / dt), 10)

    interpolated_path = interpolate_path(path, num_steps)

    # 向きを計算
    orientations = []
    for i in range(len(interpolated_path) - 1):
        dx = interpolated_path[i + 1, 0] - interpolated_path[i, 0]
        dy = interpolated_path[i + 1, 1] - interpolated_path[i, 1]
        orientations.append(np.arctan2(dy, dx))
    orientations.append(orientations[-1])

    initial_state = InitialState(
        position=interpolated_path[0],
        velocity=velocity,
        orientation=orientations[0],
        time_step=start_time,
    )

    state_list = []
    for i, (pos, ori) in enumerate(zip(interpolated_path[1:], orientations[1:])):
        state = KSState(
            position=pos,
            velocity=velocity,
            orientation=ori,
            time_step=start_time + i + 1,
        )
        state_list.append(state)

    trajectory = Trajectory(initial_time_step=start_time + 1, state_list=state_list)
    prediction = TrajectoryPrediction(trajectory=trajectory, shape=Rectangle(length=4.5, width=2.0))

    return DynamicObstacle(
        obstacle_id=vehicle_id,
        obstacle_type=ObstacleType.CAR,
        obstacle_shape=Rectangle(length=4.5, width=2.0),
        initial_state=initial_state,
        prediction=prediction,
    )


def simulate_t_intersection(scenario_path: str, output_path: str = "tmp/t_intersection.gif"):
    """T字交差点シミュレーション"""
    print(f"Loading scenario: {scenario_path}")
    scenario = load_scenario(scenario_path)

    # T字交差点を探す
    t_intersections = find_t_intersections(scenario)
    print(f"Found {len(t_intersections)} T-intersections")

    if not t_intersections:
        print("No T-intersections found, looking for any intersection...")
        # T字がなければ任意の交差点を使用
        for intersection in scenario.lanelet_network.intersections:
            center_positions = []
            for incoming in intersection.incomings:
                for lanelet_id in incoming.incoming_lanelets:
                    lanelet = scenario.lanelet_network.find_lanelet_by_id(lanelet_id)
                    if lanelet:
                        center_positions.append(lanelet.center_vertices[-1])
            if center_positions:
                center = np.mean(center_positions, axis=0)
                t_intersections.append({
                    'intersection': intersection,
                    'center': center,
                    'num_incomings': len(intersection.incomings)
                })
                if len(t_intersections) >= 5:
                    break

    if not t_intersections:
        print("No intersections found!")
        return

    # 最初のT字交差点を使用
    selected = t_intersections[0]
    intersection = selected['intersection']
    center = selected['center']
    print(f"Selected intersection at {center} with {selected['num_incomings']} incomings")

    # 複数の経路を生成
    all_paths = []
    for route_type in ['straight', 'left', 'right']:
        paths = create_path_through_intersection(scenario, intersection, route_type)
        all_paths.extend(paths)

    print(f"Generated {len(all_paths)} paths through intersection")

    if not all_paths:
        print("No valid paths found!")
        return

    # 車両を作成（複数台、時間をずらして）
    vehicles = []
    vehicle_id = 200000

    # 経路を選択して車両を配置
    selected_paths = all_paths[:min(6, len(all_paths))]  # 最大6台

    for i, path in enumerate(selected_paths):
        start_time = i * 20  # 20ステップ（2秒）ずつずらす
        vehicle = create_vehicle(
            vehicle_id=vehicle_id,
            path=path,
            start_time=start_time,
            velocity=8.0,  # 8 m/s = 29 km/h
        )
        vehicles.append(vehicle)
        vehicle_id += 1

    print(f"Created {len(vehicles)} vehicles")

    # シナリオに車両を追加
    for vehicle in vehicles:
        scenario.add_objects(vehicle)

    # アニメーション作成（カメラ固定）
    fig, ax = plt.subplots(figsize=(10, 10))

    # 最大時間を計算
    max_time = 0
    for vehicle in vehicles:
        if vehicle.prediction and vehicle.prediction.trajectory:
            final_time = vehicle.prediction.trajectory.state_list[-1].time_step
            max_time = max(max_time, final_time)

    print(f"Animation duration: {max_time} steps")

    # カメラ範囲（交差点中心から固定）
    view_size = 60  # 60m四方

    def animate(frame):
        ax.clear()

        renderer = MPRenderer(ax=ax)
        draw_params = MPDrawParams()
        draw_params.time_begin = frame

        scenario.draw(renderer, draw_params=draw_params)
        renderer.render()

        # カメラを交差点中心に固定
        ax.set_xlim(center[0] - view_size, center[0] + view_size)
        ax.set_ylim(center[1] - view_size, center[1] + view_size)
        ax.set_aspect("equal")
        ax.set_title(f"T-Intersection Simulation (t={frame})")

        return []

    frames = list(range(0, min(max_time + 10, 200), 2))
    anim = FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)

    Path(output_path).parent.mkdir(exist_ok=True)
    anim.save(output_path, writer="pillow", fps=10)
    print(f"Saved animation: {output_path}")
    plt.close()

    # 静止画も保存
    fig, ax = plt.subplots(figsize=(10, 10))
    renderer = MPRenderer(ax=ax)
    draw_params = MPDrawParams()
    draw_params.time_begin = 30  # 車両が見えるタイミング
    scenario.draw(renderer, draw_params=draw_params)
    renderer.render()
    ax.set_xlim(center[0] - view_size, center[0] + view_size)
    ax.set_ylim(center[1] - view_size, center[1] + view_size)
    ax.set_aspect("equal")
    ax.set_title("T-Intersection (t=30)")

    static_path = output_path.replace(".gif", "_static.png")
    plt.savefig(static_path, dpi=150, bbox_inches="tight")
    print(f"Saved static image: {static_path}")
    plt.close()


def main():
    scenario_path = "scenarios/intersection_35.1549_136.9654.xml"
    simulate_t_intersection(scenario_path, output_path="tmp/t_intersection.gif")


if __name__ == "__main__":
    main()
