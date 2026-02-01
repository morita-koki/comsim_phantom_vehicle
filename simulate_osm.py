"""OSMから変換したCommonRoadシナリオでシミュレーション"""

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
    scenario, planning_problem_set = CommonRoadFileReader(scenario_path).open()
    return scenario


def find_long_lanelets(scenario, min_length: float = 50.0):
    """長いレーンレットを探す（車両の経路として使いやすい）"""
    long_lanelets = []
    for lanelet in scenario.lanelet_network.lanelets:
        # 中心線の長さを計算
        center = lanelet.center_vertices
        length = np.sum(np.linalg.norm(np.diff(center, axis=0), axis=1))
        if length >= min_length:
            long_lanelets.append((lanelet, length))

    # 長さでソート
    long_lanelets.sort(key=lambda x: x[1], reverse=True)
    return long_lanelets


def get_lanelet_path(lanelet) -> np.ndarray:
    """レーンレットの中心線をパスとして取得"""
    return lanelet.center_vertices


def create_extended_path(scenario, start_lanelet, max_length: float = 200.0) -> np.ndarray:
    """後続のレーンレットをたどって長いパスを作成"""
    path_points = list(start_lanelet.center_vertices)
    current_lanelet = start_lanelet
    total_length = np.sum(np.linalg.norm(np.diff(start_lanelet.center_vertices, axis=0), axis=1))

    visited = {start_lanelet.lanelet_id}

    while total_length < max_length and current_lanelet.successor:
        # 後続レーンレットを探す
        next_id = None
        for succ_id in current_lanelet.successor:
            if succ_id not in visited:
                next_id = succ_id
                break

        if next_id is None:
            break

        next_lanelet = scenario.lanelet_network.find_lanelet_by_id(next_id)
        if next_lanelet is None:
            break

        visited.add(next_id)

        # パスに追加（最初の点は重複するのでスキップ）
        path_points.extend(next_lanelet.center_vertices[1:])
        total_length += np.sum(np.linalg.norm(np.diff(next_lanelet.center_vertices, axis=0), axis=1))
        current_lanelet = next_lanelet

    return np.array(path_points)


def interpolate_path(path: np.ndarray, num_points: int) -> np.ndarray:
    """パスを等間隔に補間"""
    # 累積距離を計算
    diffs = np.diff(path, axis=0)
    distances = np.sqrt((diffs ** 2).sum(axis=1))
    cumulative = np.concatenate([[0], np.cumsum(distances)])
    total_length = cumulative[-1]

    # 等間隔の距離でサンプリング
    target_distances = np.linspace(0, total_length, num_points)

    # 補間
    x_interp = np.interp(target_distances, cumulative, path[:, 0])
    y_interp = np.interp(target_distances, cumulative, path[:, 1])

    return np.column_stack([x_interp, y_interp])


def create_vehicle_on_path(
    vehicle_id: int,
    path: np.ndarray,
    start_time: int,
    velocity: float,
    dt: float = 0.1
) -> DynamicObstacle:
    """パス上を走行する車両を作成"""
    # パスの総距離
    diffs = np.diff(path, axis=0)
    distances = np.sqrt((diffs ** 2).sum(axis=1))
    total_length = distances.sum()

    # 走行時間から必要なステップ数を計算
    travel_time = total_length / velocity
    num_steps = int(travel_time / dt)

    # パスを必要なステップ数に補間
    interpolated_path = interpolate_path(path, num_steps)

    # 各点での向きを計算
    orientations = []
    for i in range(len(interpolated_path) - 1):
        dx = interpolated_path[i + 1, 0] - interpolated_path[i, 0]
        dy = interpolated_path[i + 1, 1] - interpolated_path[i, 1]
        orientations.append(np.arctan2(dy, dx))
    orientations.append(orientations[-1])  # 最後の点は前と同じ

    # 初期状態
    initial_state = InitialState(
        position=interpolated_path[0],
        velocity=velocity,
        orientation=orientations[0],
        time_step=start_time,
    )

    # 軌跡を作成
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


def simulate_scenario(scenario_path: str, output_path: str = "tmp/simulation.gif"):
    """シナリオでシミュレーションを実行"""
    print(f"Loading scenario: {scenario_path}")
    scenario = load_scenario(scenario_path)

    print(f"Lanelets: {len(scenario.lanelet_network.lanelets)}")
    print(f"Intersections: {len(scenario.lanelet_network.intersections)}")

    # 長いレーンレットを探す
    long_lanelets = find_long_lanelets(scenario, min_length=30.0)
    print(f"Found {len(long_lanelets)} lanelets with length >= 30m")

    if len(long_lanelets) < 3:
        print("Not enough long lanelets, using shorter ones")
        long_lanelets = find_long_lanelets(scenario, min_length=15.0)

    # 車両を作成（最大5台）
    vehicles = []
    used_lanelets = set()
    # 既存のIDと重複しないように大きな値から開始
    vehicle_id = 100000

    for lanelet, length in long_lanelets[:10]:  # 候補から選択
        if lanelet.lanelet_id in used_lanelets:
            continue

        # 拡張パスを作成
        path = create_extended_path(scenario, lanelet, max_length=150.0)
        if len(path) < 10:
            continue

        # 車両を作成
        start_time = len(vehicles) * 10  # 少しずつ時間をずらす
        vehicle = create_vehicle_on_path(
            vehicle_id=vehicle_id,
            path=path,
            start_time=start_time,
            velocity=8.0,  # 8 m/s ≈ 29 km/h
        )
        vehicles.append(vehicle)
        vehicle_id += 1

        # 使用したレーンレットを記録
        used_lanelets.add(lanelet.lanelet_id)

        if len(vehicles) >= 5:
            break

    print(f"Created {len(vehicles)} vehicles")

    # シナリオに車両を追加
    for vehicle in vehicles:
        scenario.add_objects(vehicle)

    # アニメーション作成
    print("Creating animation...")

    # 描画範囲を計算
    all_vertices = []
    for lanelet in scenario.lanelet_network.lanelets:
        all_vertices.extend(lanelet.center_vertices)
    all_vertices = np.array(all_vertices)

    x_min, x_max = all_vertices[:, 0].min() - 20, all_vertices[:, 0].max() + 20
    y_min, y_max = all_vertices[:, 1].min() - 20, all_vertices[:, 1].max() + 20

    # アスペクト比を維持
    x_range = x_max - x_min
    y_range = y_max - y_min

    fig, ax = plt.subplots(figsize=(12, 12 * y_range / x_range))

    # 最大時間ステップを計算
    max_time = 0
    for vehicle in vehicles:
        if vehicle.prediction and vehicle.prediction.trajectory:
            final_time = vehicle.prediction.trajectory.state_list[-1].time_step
            max_time = max(max_time, final_time)

    print(f"Animation duration: {max_time} steps")

    def animate(frame):
        ax.clear()

        renderer = MPRenderer(ax=ax)
        draw_params = MPDrawParams()
        draw_params.time_begin = frame

        scenario.draw(renderer, draw_params=draw_params)
        renderer.render()

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_title(f"Nagoya University Area Simulation (t={frame})")

        return []

    # GIFアニメーションを作成
    frames = list(range(0, min(max_time, 150), 2))  # 2ステップごと、最大150
    anim = FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)

    Path(output_path).parent.mkdir(exist_ok=True)
    anim.save(output_path, writer="pillow", fps=10)
    print(f"Saved animation: {output_path}")

    plt.close()

    # 静止画も保存
    fig, ax = plt.subplots(figsize=(12, 12 * y_range / x_range))
    renderer = MPRenderer(ax=ax)
    draw_params = MPDrawParams()
    draw_params.time_begin = 0
    scenario.draw(renderer, draw_params=draw_params)
    renderer.render()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_title("Nagoya University Area - Initial State")

    static_path = output_path.replace(".gif", "_static.png")
    plt.savefig(static_path, dpi=150, bbox_inches="tight")
    print(f"Saved static image: {static_path}")
    plt.close()


def simulate_scenario_zoomed(scenario_path: str, output_path: str = "tmp/simulation_zoomed.gif"):
    """車両周辺をズームしてシミュレーション"""
    print(f"Loading scenario: {scenario_path}")
    scenario = load_scenario(scenario_path)

    # 長いレーンレットを探す
    long_lanelets = find_long_lanelets(scenario, min_length=30.0)

    # 車両を1台だけ作成（追跡しやすくするため）
    vehicles = []
    vehicle_id = 100000

    # 最も長いパスを持つレーンレットを選択
    for lanelet, length in long_lanelets[:5]:
        path = create_extended_path(scenario, lanelet, max_length=200.0)
        if len(path) >= 20:
            vehicle = create_vehicle_on_path(
                vehicle_id=vehicle_id,
                path=path,
                start_time=0,
                velocity=10.0,  # 10 m/s = 36 km/h
            )
            vehicles.append((vehicle, path))
            vehicle_id += 1
            if len(vehicles) >= 3:
                break

    print(f"Created {len(vehicles)} vehicles")

    for vehicle, _ in vehicles:
        scenario.add_objects(vehicle)

    # メイン車両のパスを基準にズーム
    main_path = vehicles[0][1]

    # アニメーション作成
    fig, ax = plt.subplots(figsize=(10, 10))

    max_time = 0
    for vehicle, _ in vehicles:
        if vehicle.prediction and vehicle.prediction.trajectory:
            final_time = vehicle.prediction.trajectory.state_list[-1].time_step
            max_time = max(max_time, final_time)

    print(f"Animation duration: {max_time} steps")

    # ズーム範囲（車両周辺100m）
    zoom_size = 100

    def animate(frame):
        ax.clear()

        # 現在のメイン車両の位置を取得
        main_vehicle = vehicles[0][0]
        if frame < main_vehicle.initial_state.time_step:
            center = main_vehicle.initial_state.position
        elif main_vehicle.prediction and main_vehicle.prediction.trajectory:
            traj = main_vehicle.prediction.trajectory
            idx = frame - traj.initial_time_step
            if idx < 0:
                center = main_vehicle.initial_state.position
            elif idx < len(traj.state_list):
                center = traj.state_list[idx].position
            else:
                center = traj.state_list[-1].position
        else:
            center = main_vehicle.initial_state.position

        renderer = MPRenderer(ax=ax)
        draw_params = MPDrawParams()
        draw_params.time_begin = frame

        scenario.draw(renderer, draw_params=draw_params)
        renderer.render()

        # 車両中心でズーム
        ax.set_xlim(center[0] - zoom_size, center[0] + zoom_size)
        ax.set_ylim(center[1] - zoom_size, center[1] + zoom_size)
        ax.set_aspect("equal")
        ax.set_title(f"Simulation (t={frame}, zoomed)")

        return []

    frames = list(range(0, min(max_time, 200), 2))
    anim = FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)

    Path(output_path).parent.mkdir(exist_ok=True)
    anim.save(output_path, writer="pillow", fps=10)
    print(f"Saved zoomed animation: {output_path}")
    plt.close()


def main():
    # 名古屋大学のシナリオを使用
    scenario_path = "scenarios/intersection_35.1549_136.9654.xml"

    # 全体表示版
    simulate_scenario(scenario_path, output_path="tmp/nagoya_simulation.gif")

    # ズーム版
    simulate_scenario_zoomed(scenario_path, output_path="tmp/nagoya_simulation_zoomed.gif")


if __name__ == "__main__":
    main()
