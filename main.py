"""交差点シナリオでの車両シミュレーション（右左折対応）"""

import numpy as np
import matplotlib.pyplot as plt

from commonroad.scenario.scenario import Scenario, ScenarioID
from commonroad.scenario.lanelet import Lanelet, LaneletNetwork, LaneletType
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.trajectory import Trajectory
from commonroad.scenario.state import InitialState, KSState
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.geometry.shape import Rectangle
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad.visualization.draw_params import MPDrawParams


def make_lanelet(
    lanelet_id: int,
    left: np.ndarray,
    right: np.ndarray,
    predecessor: list[int] | None = None,
    successor: list[int] | None = None,
) -> Lanelet:
    """Laneletを作成"""
    center = (left + right) / 2
    return Lanelet(
        left_vertices=left,
        center_vertices=center,
        right_vertices=right,
        lanelet_id=lanelet_id,
        lanelet_type={LaneletType.URBAN},
        predecessor=predecessor or [],
        successor=successor or [],
    )


def arc_points(cx: float, cy: float, r: float, start_deg: float, end_deg: float, n: int = 8) -> np.ndarray:
    """円弧上の点を生成（度数法）"""
    angles = np.linspace(np.radians(start_deg), np.radians(end_deg), n)
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


def arc_lanelet_vertices(
    start_left: tuple, start_right: tuple,
    end_left: tuple, end_right: tuple,
    n: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """
    始点と終点のleft/right座標から、円弧状のLanelet境界を生成。
    始点・終点は明示的に指定された座標を使用し、中間点は補間。
    """
    start_left = np.array(start_left)
    start_right = np.array(start_right)
    end_left = np.array(end_left)
    end_right = np.array(end_right)

    # 中心線の始点・終点
    start_center = (start_left + start_right) / 2
    end_center = (end_left + end_right) / 2

    # ベジェ曲線で滑らかに補間（90度ターン用）
    t = np.linspace(0, 1, n)

    # 制御点：始点と終点の中間、少し外側に膨らませる
    control = (start_center + end_center) / 2
    mid_offset = (end_center - start_center)
    perp = np.array([-mid_offset[1], mid_offset[0]])
    perp = perp / np.linalg.norm(perp) if np.linalg.norm(perp) > 0 else perp
    control = control + perp * np.linalg.norm(end_center - start_center) * 0.4

    # left境界とright境界を直接補間
    # 始点と終点は明示的に指定された座標を使用
    left_vertices = []
    right_vertices = []

    for i, ti in enumerate(t):
        if i == 0:
            # 始点は明示的に指定
            left_vertices.append(start_left.copy())
            right_vertices.append(start_right.copy())
        elif i == n - 1:
            # 終点は明示的に指定
            left_vertices.append(end_left.copy())
            right_vertices.append(end_right.copy())
        else:
            # 中間点はベジェ曲線で補間
            left_pt = (1-ti)**2 * start_left + 2*(1-ti)*ti * (control + (start_left - start_center + end_left - end_center)/2) + ti**2 * end_left
            right_pt = (1-ti)**2 * start_right + 2*(1-ti)*ti * (control + (start_right - start_center + end_right - end_center)/2) + ti**2 * end_right
            left_vertices.append(left_pt)
            right_vertices.append(right_pt)

    return np.array(left_vertices), np.array(right_vertices)


def create_intersection_lanelet_network() -> LaneletNetwork:
    """
    十字交差点のLaneletネットワークを作成（左側通行）

    左側通行では進行方向に対して左側を走る：
    - 北向き車線：x < 0 側（道路の西側）
    - 南向き車線：x > 0 側（道路の東側）
    - 東向き車線：y > 0 側（道路の北側）
    - 西向き車線：y < 0 側（道路の南側）
    """
    lanelets = []

    W = 3.5   # 車線幅
    L = 30.0  # 道路長
    R = 7.0   # 交差点半径（中心からの距離）

    # ========================================
    # 進入レーン
    # ========================================

    # 南から進入（北向き）→ x: [-W, 0] 側
    lanelets.append(make_lanelet(
        10,
        left=np.array([[-W, -L], [-W, -R]]),
        right=np.array([[0, -L], [0, -R]]),
        successor=[100, 101, 102],
    ))

    # 北から進入（南向き）→ x: [0, W] 側
    lanelets.append(make_lanelet(
        20,
        left=np.array([[W, L], [W, R]]),
        right=np.array([[0, L], [0, R]]),
        successor=[200, 201, 202],
    ))

    # 東から進入（西向き）→ y: [-W, 0] 側
    lanelets.append(make_lanelet(
        30,
        left=np.array([[L, -W], [R, -W]]),
        right=np.array([[L, 0], [R, 0]]),
        successor=[300, 301, 302],
    ))

    # 西から進入（東向き）→ y: [0, W] 側
    lanelets.append(make_lanelet(
        40,
        left=np.array([[-L, W], [-R, W]]),
        right=np.array([[-L, 0], [-R, 0]]),
        successor=[400, 401, 402],
    ))

    # ========================================
    # 退出レーン
    # ========================================

    # 北へ退出（北向き）→ x: [-W, 0] 側
    lanelets.append(make_lanelet(
        11,
        left=np.array([[-W, R], [-W, L]]),
        right=np.array([[0, R], [0, L]]),
        predecessor=[100, 302, 401],
    ))

    # 南へ退出（南向き）→ x: [0, W] 側
    lanelets.append(make_lanelet(
        21,
        left=np.array([[W, -R], [W, -L]]),
        right=np.array([[0, -R], [0, -L]]),
        predecessor=[200, 101, 402],
    ))

    # 西へ退出（西向き）→ y: [-W, 0] 側
    lanelets.append(make_lanelet(
        31,
        left=np.array([[-R, -W], [-L, -W]]),
        right=np.array([[-R, 0], [-L, 0]]),
        predecessor=[300, 201, 102],
    ))

    # 東へ退出（東向き）→ y: [0, W] 側
    lanelets.append(make_lanelet(
        41,
        left=np.array([[R, W], [L, W]]),
        right=np.array([[R, 0], [L, 0]]),
        predecessor=[400, 301, 202],
    ))

    # ========================================
    # 交差点内 - 直進
    # ========================================

    # 南→北 直進 (ID: 100) x: [-W, 0]
    lanelets.append(make_lanelet(
        100,
        left=np.array([[-W, -R], [-W, R]]),
        right=np.array([[0, -R], [0, R]]),
        predecessor=[10],
        successor=[11],
    ))

    # 北→南 直進 (ID: 200) x: [0, W]
    lanelets.append(make_lanelet(
        200,
        left=np.array([[W, R], [W, -R]]),
        right=np.array([[0, R], [0, -R]]),
        predecessor=[20],
        successor=[21],
    ))

    # 東→西 直進 (ID: 300) y: [-W, 0]
    lanelets.append(make_lanelet(
        300,
        left=np.array([[R, -W], [-R, -W]]),
        right=np.array([[R, 0], [-R, 0]]),
        predecessor=[30],
        successor=[31],
    ))

    # 西→東 直進 (ID: 400) y: [0, W]
    lanelets.append(make_lanelet(
        400,
        left=np.array([[-R, W], [R, W]]),
        right=np.array([[-R, 0], [R, 0]]),
        predecessor=[40],
        successor=[41],
    ))

    # ========================================
    # 交差点内 - 右左折（境界点を明示的に接続）
    # ========================================
    n_arc = 10

    # 進入・退出レーンの端点座標
    # 南から進入(10): left=(-W,-R), right=(0,-R)
    # 北から進入(20): left=(W,R), right=(0,R)
    # 東から進入(30): left=(R,-W), right=(R,0)
    # 西から進入(40): left=(-R,W), right=(-R,0)
    # 北へ退出(11): left=(-W,R), right=(0,R)
    # 南へ退出(21): left=(W,-R), right=(0,-R)
    # 西へ退出(31): left=(-R,-W), right=(-R,0)
    # 東へ退出(41): left=(R,W), right=(R,0)

    # 南から右折（東へ）ID: 101
    # 進入(10)終端 → 退出(41)始端
    left_101, right_101 = arc_lanelet_vertices(
        start_left=(-W, -R), start_right=(0, -R),
        end_left=(R, W), end_right=(R, 0),
        n=n_arc
    )
    lanelets.append(make_lanelet(101, left_101, right_101, predecessor=[10], successor=[41]))

    # 南から左折（西へ）ID: 102
    # 進入(10)終端 → 退出(31)始端
    left_102, right_102 = arc_lanelet_vertices(
        start_left=(-W, -R), start_right=(0, -R),
        end_left=(-R, -W), end_right=(-R, 0),
        n=n_arc
    )
    lanelets.append(make_lanelet(102, left_102, right_102, predecessor=[10], successor=[31]))

    # 北から右折（西へ）ID: 201
    # 進入(20)終端 → 退出(31)始端
    left_201, right_201 = arc_lanelet_vertices(
        start_left=(W, R), start_right=(0, R),
        end_left=(-R, -W), end_right=(-R, 0),
        n=n_arc
    )
    lanelets.append(make_lanelet(201, left_201, right_201, predecessor=[20], successor=[31]))

    # 北から左折（東へ）ID: 202
    # 進入(20)終端 → 退出(41)始端
    left_202, right_202 = arc_lanelet_vertices(
        start_left=(W, R), start_right=(0, R),
        end_left=(R, W), end_right=(R, 0),
        n=n_arc
    )
    lanelets.append(make_lanelet(202, left_202, right_202, predecessor=[20], successor=[41]))

    # 東から右折（南へ）ID: 301
    # 進入(30)終端 → 退出(21)始端
    left_301, right_301 = arc_lanelet_vertices(
        start_left=(R, -W), start_right=(R, 0),
        end_left=(W, -R), end_right=(0, -R),
        n=n_arc
    )
    lanelets.append(make_lanelet(301, left_301, right_301, predecessor=[30], successor=[21]))

    # 東から左折（北へ）ID: 302
    # 進入(30)終端 → 退出(11)始端
    left_302, right_302 = arc_lanelet_vertices(
        start_left=(R, -W), start_right=(R, 0),
        end_left=(-W, R), end_right=(0, R),
        n=n_arc
    )
    lanelets.append(make_lanelet(302, left_302, right_302, predecessor=[30], successor=[11]))

    # 西から右折（北へ）ID: 401
    # 進入(40)終端 → 退出(11)始端
    left_401, right_401 = arc_lanelet_vertices(
        start_left=(-R, W), start_right=(-R, 0),
        end_left=(-W, R), end_right=(0, R),
        n=n_arc
    )
    lanelets.append(make_lanelet(401, left_401, right_401, predecessor=[40], successor=[11]))

    # 西から左折（南へ）ID: 402
    # 進入(40)終端 → 退出(21)始端
    left_402, right_402 = arc_lanelet_vertices(
        start_left=(-R, W), start_right=(-R, 0),
        end_left=(W, -R), end_right=(0, -R),
        n=n_arc
    )
    lanelets.append(make_lanelet(402, left_402, right_402, predecessor=[40], successor=[21]))

    return LaneletNetwork.create_from_lanelet_list(lanelets)


def generate_path(entry: str, exit_dir: str, num_points: int = 60) -> np.ndarray:
    """交差点を通過するパスを生成"""
    W = 3.5
    L = 30.0
    R = 7.0
    c = W / 2  # 車線中央オフセット

    # 右折・左折の半径（Laneletと同じ値）
    r_right = W + c  # 右折用（中央を通る）
    r_left = R - W / 2 + c  # 左折用

    def line(p1, p2, n):
        return np.linspace(np.array(p1), np.array(p2), n)

    def arc(cx, cy, r, start_deg, end_deg, n):
        angles = np.linspace(np.radians(start_deg), np.radians(end_deg), n)
        return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])

    n1, n2, n3 = num_points // 3, num_points // 3, num_points - 2 * (num_points // 3)

    # 各経路を定義
    paths = {
        # 南から
        ("south", "north"): np.vstack([
            line((-c, -L), (-c, -R), n1),
            line((-c, -R), (-c, R), n2)[1:],
            line((-c, R), (-c, L), n3)[1:],
        ]),
        ("south", "east"): np.vstack([  # 右折
            line((-c, -L), (-c, -r_right), n1),
            arc(0, 0, r_right, -90, 0, n2)[1:],
            line((r_right, c), (L, c), n3)[1:],
        ]),
        ("south", "west"): np.vstack([  # 左折
            line((-c, -L), (-c, -R + r_left), n1),
            arc(-R, -R, r_left, 0, 90, n2)[1:],
            line((-R + r_left, -c), (-L, -c), n3)[1:],
        ]),
        # 北から
        ("north", "south"): np.vstack([
            line((c, L), (c, R), n1),
            line((c, R), (c, -R), n2)[1:],
            line((c, -R), (c, -L), n3)[1:],
        ]),
        ("north", "west"): np.vstack([  # 右折
            line((c, L), (c, r_right), n1),
            arc(0, 0, r_right, 90, 180, n2)[1:],
            line((-r_right, -c), (-L, -c), n3)[1:],
        ]),
        ("north", "east"): np.vstack([  # 左折
            line((c, L), (c, R - r_left), n1),
            arc(R, R, r_left, 180, 270, n2)[1:],
            line((R - r_left, c), (L, c), n3)[1:],
        ]),
        # 東から
        ("east", "west"): np.vstack([
            line((L, -c), (R, -c), n1),
            line((R, -c), (-R, -c), n2)[1:],
            line((-R, -c), (-L, -c), n3)[1:],
        ]),
        ("east", "south"): np.vstack([  # 右折
            line((L, -c), (r_right, -c), n1),
            arc(0, 0, r_right, 0, -90, n2)[1:],
            line((c, -r_right), (c, -L), n3)[1:],
        ]),
        ("east", "north"): np.vstack([  # 左折
            line((L, -c), (R - r_left, -c), n1),
            arc(R, -R, r_left, 180, 90, n2)[1:],
            line((-c, -R + r_left), (-c, L), n3)[1:],
        ]),
        # 西から
        ("west", "east"): np.vstack([
            line((-L, c), (-R, c), n1),
            line((-R, c), (R, c), n2)[1:],
            line((R, c), (L, c), n3)[1:],
        ]),
        ("west", "north"): np.vstack([  # 右折
            line((-L, c), (-r_right, c), n1),
            arc(0, 0, r_right, 180, 90, n2)[1:],
            line((-c, r_right), (-c, L), n3)[1:],
        ]),
        ("west", "south"): np.vstack([  # 左折
            line((-L, c), (-R + r_left, c), n1),
            arc(-R, R, r_left, 270, 360, n2)[1:],
            line((-R + r_left, c), (c, -L), n3)[1:],
        ]),
    }

    return paths[(entry, exit_dir)]


def create_vehicle_trajectory(waypoints: np.ndarray, start_time: int, velocity: float):
    """車両軌跡を作成"""
    orientations = []
    for i in range(len(waypoints)):
        if i < len(waypoints) - 1:
            d = waypoints[i + 1] - waypoints[i]
        else:
            d = waypoints[i] - waypoints[i - 1]
        orientations.append(np.arctan2(d[1], d[0]))

    initial_state = InitialState(
        position=waypoints[0],
        velocity=velocity,
        orientation=orientations[0],
        time_step=start_time,
    )

    state_list = [
        KSState(position=waypoints[i], velocity=velocity, orientation=orientations[i], time_step=start_time + i)
        for i in range(1, len(waypoints))
    ]

    return initial_state, Trajectory(initial_time_step=start_time + 1, state_list=state_list)


def create_scenario() -> Scenario:
    """交差点シナリオを作成"""
    scenario = Scenario(dt=0.1, scenario_id=ScenarioID(country_id="JPN", map_name="intersection", map_id=1))
    scenario.add_objects(create_intersection_lanelet_network())

    shape = Rectangle(length=4.5, width=2.0)

    vehicles = [
        (1000, "south", "north", 0, 8.0),    # 直進
        (1001, "west", "north", 15, 6.0),    # 右折
        (1002, "east", "south", 30, 6.0),    # 右折
        (1003, "south", "east", 50, 5.0),    # 右折
        (1004, "north", "west", 70, 5.0),    # 右折
    ]

    for vid, entry, exit_dir, start, vel in vehicles:
        path = generate_path(entry, exit_dir, 60)
        init, traj = create_vehicle_trajectory(path, start, vel)
        scenario.add_objects(DynamicObstacle(
            obstacle_id=vid,
            obstacle_type=ObstacleType.CAR,
            obstacle_shape=shape,
            initial_state=init,
            prediction=TrajectoryPrediction(trajectory=traj, shape=shape),
        ))

    return scenario


def simulate_and_visualize(scenario: Scenario, save_animation: bool = False):
    """シミュレーションを実行して可視化"""
    import os
    os.makedirs("tmp", exist_ok=True)

    time_steps = range(0, 130)

    if save_animation:
        for t in time_steps:
            fig, ax = plt.subplots(figsize=(10, 10))
            renderer = MPRenderer(ax=ax)
            draw_params = MPDrawParams()
            draw_params.time_begin = t
            scenario.draw(renderer, draw_params=draw_params)
            renderer.render()
            ax.set_xlim(-35, 35)
            ax.set_ylim(-35, 35)
            ax.set_aspect("equal")
            ax.set_title(f"Intersection (t = {t * scenario.dt:.1f} s)")
            plt.savefig(f"tmp/frame_{t:03d}.png", dpi=100, bbox_inches="tight")
            plt.close()
        print(f"Saved: tmp/frame_000.png ~ tmp/frame_{len(time_steps)-1:03d}.png")
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, t in zip(axes.flatten(), [0, 25, 50, 75, 100, 129]):
            renderer = MPRenderer(ax=ax)
            draw_params = MPDrawParams()
            draw_params.time_begin = t
            scenario.draw(renderer, draw_params=draw_params)
            renderer.render()
            ax.set_xlim(-35, 35)
            ax.set_ylim(-35, 35)
            ax.set_aspect("equal")
            ax.set_title(f"t = {t * scenario.dt:.1f} s")
        plt.tight_layout()
        plt.savefig("intersection_simulation.png", dpi=150)
        print("Saved: intersection_simulation.png")


def main():
    print("Creating intersection scenario...")
    scenario = create_scenario()
    print(f"Lanelets: {len(scenario.lanelet_network.lanelets)}, Vehicles: {len(scenario.obstacles)}")
    print("Running simulation...")
    simulate_and_visualize(scenario, save_animation=True)
    print("Done!")


if __name__ == "__main__":
    main()
