"""OSMから交差点データをダウンロードしてCommonRoad形式に変換"""

import matplotlib.pyplot as plt
from pathlib import Path

from crdesigner.common.config.osm_config import osm_config
from crdesigner.common.config.general_config import general_config
from crdesigner.map_conversion.osm2cr.converter_modules.osm_operations.downloader import (
    download_around_map,
)
from crdesigner.map_conversion.osm2cr.converter_modules.converter import GraphScenario
from crdesigner.map_conversion.osm2cr.converter_modules.cr_operations.export import (
    convert_to_scenario,
)

from commonroad.visualization.mp_renderer import MPRenderer
from commonroad.visualization.draw_params import MPDrawParams
from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
from commonroad.planning.planning_problem import PlanningProblemSet


def download_osm_intersection(
    lat: float,
    lon: float,
    radius: float = 150,
    output_dir: str = "scenarios",
) -> str:
    """
    指定した座標周辺のOSMデータをダウンロードしてCommonRoad形式に変換

    Args:
        lat: 緯度
        lon: 経度
        radius: ダウンロード範囲の半径（メートル）
        output_dir: 出力ディレクトリ

    Returns:
        保存したシナリオファイルのパス
    """
    # 出力ディレクトリを作成
    Path(output_dir).mkdir(exist_ok=True)

    # OSMファイルの保存先を設定
    osm_config.SAVE_PATH = output_dir + "/"
    Path(osm_config.SAVE_PATH).mkdir(exist_ok=True)

    # より多くの道路タイプを有効化
    highways = osm_config.ACCEPTED_HIGHWAYS_MAINLAYER
    highways["unclassified"] = True
    highways["service"] = True

    print(f"Downloading OSM data around ({lat}, {lon}) with radius {radius}m...")

    # OSMデータをダウンロード
    osm_filename = f"osm_{lat:.4f}_{lon:.4f}.osm"
    download_around_map(osm_filename, lat, lon, radius)
    osm_file = osm_config.SAVE_PATH + osm_filename
    print(f"Downloaded: {osm_file}")

    # OSMをCommonRoadに変換
    print("Converting to CommonRoad format...")

    # 設定を調整
    general_config.map_name = f"OSM_{lat:.4f}_{lon:.4f}"

    # グラフシナリオを作成
    graph_scenario = GraphScenario(osm_file)

    # CommonRoadシナリオに変換（GraphScenarioのgraph属性を渡す）
    scenario = convert_to_scenario(graph_scenario.graph)

    print(f"Conversion complete!")
    print(f"  - Lanelets: {len(scenario.lanelet_network.lanelets)}")
    print(f"  - Intersections: {len(scenario.lanelet_network.intersections)}")

    # シナリオを保存
    scenario_path = f"{output_dir}/intersection_{lat:.4f}_{lon:.4f}.xml"
    writer = CommonRoadFileWriter(
        scenario=scenario,
        planning_problem_set=PlanningProblemSet(),
    )
    writer.write_to_file(scenario_path, OverwriteExistingFile.ALWAYS)
    print(f"Saved scenario: {scenario_path}")

    return scenario_path, scenario


def visualize_scenario(scenario, save_path: str = None):
    """シナリオを可視化"""
    fig, ax = plt.subplots(figsize=(14, 14))
    renderer = MPRenderer(ax=ax)

    draw_params = MPDrawParams()
    scenario.draw(renderer, draw_params=draw_params)
    renderer.render()

    ax.set_aspect("equal")
    ax.set_title(f"OSM Intersection ({len(scenario.lanelet_network.lanelets)} lanelets)")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization: {save_path}")

    plt.show()


def main():
    # 例: 東京駅付近の交差点
    # 日本の交差点の例（東京・丸の内）
    lat = 35.6812
    lon = 139.7671

    # ダウンロードと変換（半径を大きく）
    scenario_path, scenario = download_osm_intersection(
        lat=lat,
        lon=lon,
        radius=300,  # 300mに拡大
        output_dir="scenarios",
    )

    # 可視化
    visualize_scenario(scenario, save_path="tmp/osm_intersection.png")


if __name__ == "__main__":
    main()
