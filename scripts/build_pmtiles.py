#!/usr/bin/env python3
"""
ひまわり9号 AHI JP01 (.DAT) を EPSG:3857 RGBA GeoTIFF -> MBTiles -> PMTiles に変換するスクリプト。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyproj
import rasterio
from dask import compute as dask_compute
from PIL import Image
from pyresample.geometry import AreaDefinition
from rasterio.enums import ColorInterp
from rasterio.transform import from_bounds
from satpy import Scene

JST = timezone(timedelta(hours=9))
WEB_MERCATOR_INITIAL_RES = 2.0 * math.pi * 6378137.0 / 256.0  # zoom=0: 約 156543.0339 m/px
MAX_MERCATOR_LAT = 85.05112878

PRODUCT_MAX_ZOOM: dict[str, int] = {
    "true_color": 8,
    "vis_red": 8,
    "vis_blue": 7,
    "vis_green": 7,
    "nir": 7,
    "ir": 6,
    "band": 6,
}

PRODUCT_DEFAULT_BAND: dict[str, str] = {
    "vis_red": "B03",
    "vis_blue": "B01",
    "vis_green": "B02",
    "nir": "B04",
    "ir": "B13",
    "band": "B13",
}


def resolve_max_zoom_for_band(product_type: str, band_id: str, requested_max_zoom: int) -> int:
    """要求された max_zoom とバンド別最高解像度から実効 max_zoom を決定する。"""
    if requested_max_zoom > 0:
        return requested_max_zoom
    ptype = product_type.strip().lower()
    if ptype == "band" and re.match(r"^B(0[1-9]|1[0-6])$", band_id.upper()):
        num = int(band_id.upper()[1:])
        if num == 3:
            return 8
        if num in (1, 2, 4):
            return 7
        return 6
    return PRODUCT_MAX_ZOOM.get(ptype, 8)


def write_github_output(values: dict[str, str]) -> None:
    """GitHub Actions の $GITHUB_OUTPUT に値を追記する。"""
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    """外部コマンドを実行し、標準出力/エラーをログに表示する。"""
    print(f"[CMD] {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    elapsed = time.perf_counter() - t0
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr)
    print(f"[TIME] {cmd[0]}: {elapsed:.2f}s")
    if proc.returncode != 0:
        raise RuntimeError(f"コマンド失敗 (exit={proc.returncode}): {' '.join(cmd)}")
    return proc


def compute_target_mercator_area(
    src_area,
    area_id: str,
    max_zoom: int,
    res_zoom_cap: int = 9,
) -> tuple[AreaDefinition, tuple[float, float, float, float], tuple[float, float, float, float]]:
    """
    元衛星投影 (GEOS) の有効範囲を EPSG:3857 の AreaDefinition に変換する。
    """
    xmin_s, ymin_s, xmax_s, ymax_s = src_area.area_extent
    src_crs = getattr(src_area, "crs", None)
    if src_crs is None:
        src_crs = pyproj.CRS.from_dict(src_area.proj_dict)

    to_wgs84 = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    to_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    # 4辺 + 内部グリッドをサンプルして有効な地球上の緯度経度範囲を求める
    xs_line = np.linspace(xmin_s, xmax_s, 120)
    ys_line = np.linspace(ymin_s, ymax_s, 120)
    gx, gy = np.meshgrid(np.linspace(xmin_s, xmax_s, 40), np.linspace(ymin_s, ymax_s, 40))

    sample_x = np.concatenate(
        [
            xs_line,
            xs_line,
            np.full_like(ys_line, xmin_s),
            np.full_like(ys_line, xmax_s),
            gx.ravel(),
        ]
    )
    sample_y = np.concatenate(
        [
            np.full_like(xs_line, ymin_s),
            np.full_like(xs_line, ymax_s),
            ys_line,
            ys_line,
            gy.ravel(),
        ]
    )

    lons, lats = to_wgs84.transform(sample_x, sample_y)
    valid = (
        np.isfinite(lons)
        & np.isfinite(lats)
        & (lons >= -180.0)
        & (lons <= 180.0)
        & (lats >= -MAX_MERCATOR_LAT)
        & (lats <= MAX_MERCATOR_LAT)
    )
    if not np.any(valid):
        raise RuntimeError("元データの投影範囲から有効な緯度経度を取得できませんでした。")

    lon_min = float(np.min(lons[valid]))
    lon_max = float(np.max(lons[valid]))
    lat_min = float(np.min(lats[valid]))
    lat_max = float(np.max(lats[valid]))

    mx, my = to_3857.transform(lons[valid], lats[valid])
    xmin_m = float(np.min(mx))
    xmax_m = float(np.max(mx))
    ymin_m = float(np.min(my))
    ymax_m = float(np.max(my))

    # 意図せず1段低いズームへ落ちるのを防ぐため max_zoom 解像度より 2% 細かくする
    target_zoom = min(max_zoom, res_zoom_cap)
    pixel_size_m = (WEB_MERCATOR_INITIAL_RES / (2 ** target_zoom)) * 0.98

    width = max(1, int(math.ceil((xmax_m - xmin_m) / pixel_size_m)))
    height = max(1, int(math.ceil((ymax_m - ymin_m) / pixel_size_m)))

    # ピクセルサイズを保って右端・下端を整える
    xmax_aligned = xmin_m + width * pixel_size_m
    ymin_aligned = ymax_m - height * pixel_size_m

    target_area = AreaDefinition(
        area_id=f"himawari_{area_id.lower()}_epsg3857",
        description=f"Himawari-9 AHI {area_id} Web Mercator",
        proj_id="EPSG:3857",
        projection="EPSG:3857",
        width=width,
        height=height,
        area_extent=(xmin_m, ymin_aligned, xmax_aligned, ymax_m),
    )

    print(
        f"[INFO] 対象範囲 WGS84: lon=[{lon_min:.4f}, {lon_max:.4f}], lat=[{lat_min:.4f}, {lat_max:.4f}]"
    )
    print(
        f"[INFO] 対象範囲 EPSG:3857: [{xmin_m:.1f}, {ymin_aligned:.1f}, {xmax_aligned:.1f}, {ymax_m:.1f}] "
        f"size={width}x{height} px, pixel={pixel_size_m:.2f} m/px"
    )
    return target_area, (lon_min, lat_min, lon_max, lat_max), (xmin_m, ymin_aligned, xmax_aligned, ymax_m)


def to_reflectance(data_array) -> np.ndarray:
    """satpy DataArray を 0〜1 基準の反射率 float32 配列に変換する。"""
    arr = np.asarray(data_array.values, dtype=np.float32)
    units = str(data_array.attrs.get("units", "")).strip()
    if units == "%":
        return arr / 100.0
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and float(np.nanpercentile(finite, 99)) > 2.0:
        return arr / 100.0
    return arr


def array_to_reflectance(raw_arr: np.ndarray, attrs: dict) -> np.ndarray:
    """事前評価済み ndarray を 0〜1 基準の反射率 float32 配列に変換する（パーセンタイル計算を間引き高速化）。"""
    arr = np.asarray(raw_arr, dtype=np.float32)
    units = str(attrs.get("units", "")).strip()
    if units == "%":
        return arr / 100.0
    # 巨大配列での全件ソートを避けるため、最大約 50,000 点のストライド標本で判定
    step = max(1, arr.size // 50000)
    sample = arr.ravel()[::step]
    finite = sample[np.isfinite(sample)]
    if finite.size > 0 and float(np.nanpercentile(finite, 99)) > 2.0:
        return arr / 100.0
    return arr


def build_resample_kwargs(
    resampler: str,
    radius_of_influence: int,
    resample_cache_dir: str,
) -> dict:
    """resampler に応じた satpy/pyresample の高速化オプション辞書を作成する。"""
    kwargs: dict = {}
    if resampler in ("nearest", "bilinear"):
        if radius_of_influence > 0:
            kwargs["radius_of_influence"] = radius_of_influence
        if resampler == "bilinear":
            kwargs["reduce_data"] = True
    if resample_cache_dir.strip():
        cache_path = Path(resample_cache_dir.strip())
        cache_path.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(cache_path)
    return kwargs


def write_rgba_geotiff(
    out_tif: Path,
    extent_3857: tuple[float, float, float, float],
    r_u8: np.ndarray,
    g_u8: np.ndarray,
    b_u8: np.ndarray,
    a_u8: np.ndarray,
    tif_compress: str = "NONE",
) -> None:
    """RGBA uint8 配列を EPSG:3857 GeoTIFF へ書き出す。"""
    xmin, ymin, xmax, ymax = extent_3857
    height, width = r_u8.shape
    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)

    t_tif = time.perf_counter()
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    tif_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 4,
        "dtype": np.uint8,
        "crs": "EPSG:3857",
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    compress_upper = tif_compress.strip().upper()
    if compress_upper and compress_upper != "NONE":
        tif_profile["compress"] = compress_upper

    with rasterio.open(out_tif, "w", **tif_profile) as dst:
        dst.write(r_u8, 1)
        dst.write(g_u8, 2)
        dst.write(b_u8, 3)
        dst.write(a_u8, 4)
        dst.colorinterp = [
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha,
        ]
        dst.set_band_description(1, "Red")
        dst.set_band_description(2, "Green")
        dst.set_band_description(3, "Blue")
        dst.set_band_description(4, "Alpha")
    print(
        f"[TIME] GeoTIFF 書き出し (compress={compress_upper or 'NONE'}): {time.perf_counter() - t_tif:.2f}s"
    )
    print(f"[OK] RGBA GeoTIFF 出力完了: {out_tif} ({width}x{height})")


def render_grayscale_band_geotiff(
    scn: Scene,
    band_id: str,
    target_area: AreaDefinition,
    extent_3857: tuple[float, float, float, float],
    out_tif: Path,
    resampler: str,
    gamma: float,
    gain: float,
    radius_of_influence: int = 10000,
    resample_cache_dir: str = "",
    tif_compress: str = "NONE",
    ir_min_k: float = 190.0,
    ir_max_k: float = 310.0,
) -> None:
    """
    単バンド (B01〜B16) を白黒（グレースケール RGBA: R=G=B）で EPSG:3857 GeoTIFF 化する。
    B05〜B16 の赤外バンドは輝度温度(K)を反転し、雲頂低温=白 / 海面高温=黒とする。
    """
    band_upper = band_id.strip().upper()
    band_num = int(band_upper[1:]) if re.match(r"^B(0[1-9]|1[0-6])$", band_upper) else 3
    is_thermal = band_num >= 5

    t_load = time.perf_counter()
    scn.load([band_upper])
    print(f"[TIME] scn.load(['{band_upper}']): {time.perf_counter() - t_load:.2f}s")

    t_resample = time.perf_counter()
    resample_kwargs = build_resample_kwargs(resampler, radius_of_influence, resample_cache_dir)
    print(f"[INFO] grayscale resample 開始: band={band_upper}, thermal={is_thermal}, resampler={resampler}")
    local_scn = scn.resample(target_area, resampler=resampler, **resample_kwargs)

    t_compute = time.perf_counter()
    (raw_arr,) = dask_compute(local_scn[band_upper].data)
    print(
        f"[TIME] resample + dask.compute: {time.perf_counter() - t_resample:.2f}s "
        f"(compute単体: {time.perf_counter() - t_compute:.2f}s)"
    )

    t_gray = time.perf_counter()
    arr = np.asarray(raw_arr, dtype=np.float32)
    valid = np.isfinite(arr)

    if is_thermal:
        # 輝度温度(K)を反転して正規化（低温=1.0[白], 高温=0.0[黒]）
        denom = max(1.0, ir_max_k - ir_min_k)
        norm = 1.0 - np.clip((arr - ir_min_k) / denom, 0.0, 1.0)
        inv_gamma = 1.0 / max(0.1, gamma)
        gray_u8 = np.clip(np.rint(np.power(np.where(valid, norm, 0.0), inv_gamma) * 255.0), 0, 255).astype(np.uint8)
    else:
        refl = array_to_reflectance(arr, local_scn[band_upper].attrs)
        inv_gamma = 1.0 / max(0.1, gamma)
        safe = np.where(valid, np.clip(refl * gain, 0.0, 1.0), 0.0)
        gray_u8 = np.clip(np.rint(np.power(safe, inv_gamma) * 255.0), 0, 255).astype(np.uint8)

    a_u8 = np.where(valid, 255, 0).astype(np.uint8)
    print(f"[TIME] グレースケール変換: {time.perf_counter() - t_gray:.2f}s")

    write_rgba_geotiff(
        out_tif=out_tif,
        extent_3857=extent_3857,
        r_u8=gray_u8,
        g_u8=gray_u8,
        b_u8=gray_u8,
        a_u8=a_u8,
        tif_compress=tif_compress,
    )


# def render_simple_rgb_geotiff(
#     scn: Scene,
#     target_area: AreaDefinition,
#     extent_3857: tuple[float, float, float, float],
#     out_tif: Path,
#     resampler: str,
#     gamma: float,
#     gain: float,
#     nir_green_weight: float,
# ) -> None:
def render_simple_rgb_geotiff(
    scn: Scene,
    target_area: AreaDefinition,
    extent_3857: tuple[float, float, float, float],
    out_tif: Path,
    resampler: str,
    gamma: float,
    gain: float,
    nir_green_weight: float,
    radius_of_influence: int = 10000,
    resample_cache_dir: str = "",
    tif_compress: str = "NONE",
) -> None:
    """
    B03(Red) / B02(Green) / B01(Blue) (+ B04が存在すればハイブリッドグリーン補正) から
    RGBA 8bit EPSG:3857 GeoTIFF を生成する。
    """
    available = set(scn.available_dataset_names())
    load_bands = [b for b in ("B01", "B02", "B03") if b in available]
    if len(load_bands) < 3:
        raise RuntimeError(f"true_color に必要な B01/B02/B03 が不足しています: available={sorted(available)}")
    use_b04 = ("B04" in available) and (nir_green_weight > 0.0)
    if use_b04:
        load_bands.append("B04")

    print(f"[INFO] simple_rgb ロード対象バンド: {load_bands} (use_b04={use_b04}, weight={nir_green_weight})")
    t_load = time.perf_counter()
    scn.load(load_bands)
    print(f"[TIME] scn.load({load_bands}): {time.perf_counter() - t_load:.2f}s")

    # local_scn = scn.resample(target_area, resampler=resampler)
    t_resample = time.perf_counter()
    resample_kwargs = build_resample_kwargs(resampler, radius_of_influence, resample_cache_dir)
    print(f"[INFO] resample 開始: resampler={resampler}, kwargs={resample_kwargs}")
    local_scn = scn.resample(target_area, resampler=resampler, **resample_kwargs)

    # red = to_reflectance(local_scn["B03"])
    # green_raw = to_reflectance(local_scn["B02"])
    # blue = to_reflectance(local_scn["B01"])
    #
    # valid = np.isfinite(red) & np.isfinite(green_raw) & np.isfinite(blue)
    # if use_b04:
    #     nir = to_reflectance(local_scn["B04"])
    #     valid &= np.isfinite(nir)
    #     green = (1.0 - nir_green_weight) * green_raw + nir_green_weight * nir
    # else:
    #     green = green_raw
    t_compute = time.perf_counter()
    raw_targets = [local_scn["B03"].data, local_scn["B02"].data, local_scn["B01"].data]
    if use_b04:
        raw_targets.append(local_scn["B04"].data)
    computed = dask_compute(*raw_targets)
    print(
        f"[TIME] resample + dask.compute: {time.perf_counter() - t_resample:.2f}s "
        f"(compute単体: {time.perf_counter() - t_compute:.2f}s)"
    )

    t_rgb = time.perf_counter()
    red = array_to_reflectance(computed[0], local_scn["B03"].attrs)
    green_raw = array_to_reflectance(computed[1], local_scn["B02"].attrs)
    blue = array_to_reflectance(computed[2], local_scn["B01"].attrs)

    valid = np.isfinite(red) & np.isfinite(green_raw) & np.isfinite(blue)
    if use_b04:
        nir = array_to_reflectance(computed[3], local_scn["B04"].attrs)
        valid &= np.isfinite(nir)
        green = (1.0 - nir_green_weight) * green_raw + nir_green_weight * nir
    else:
        green = green_raw

    inv_gamma = 1.0 / max(0.1, gamma)

    def enhance(ch: np.ndarray) -> np.ndarray:
        safe = np.where(valid, np.clip(ch * gain, 0.0, 1.0), 0.0)
        stretched = np.power(safe, inv_gamma)
        return np.clip(np.rint(stretched * 255.0), 0, 255).astype(np.uint8)

    r_u8 = enhance(red)
    g_u8 = enhance(green)
    b_u8 = enhance(blue)
    a_u8 = np.where(valid, 255, 0).astype(np.uint8)
    print(f"[TIME] RGB ガンマ補正・uint8 変換: {time.perf_counter() - t_rgb:.2f}s")

    # xmin, ymin, xmax, ymax = extent_3857
    # height, width = r_u8.shape
    # transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
    # ...
    write_rgba_geotiff(
        out_tif=out_tif,
        extent_3857=extent_3857,
        r_u8=r_u8,
        g_u8=g_u8,
        b_u8=b_u8,
        a_u8=a_u8,
        tif_compress=tif_compress,
    )


# def render_satpy_true_color_geotiff(
#     scn: Scene,
#     target_area: AreaDefinition,
#     out_tif: Path,
#     resampler: str,
# ) -> None:
def render_satpy_true_color_geotiff(
    scn: Scene,
    target_area: AreaDefinition,
    out_tif: Path,
    resampler: str,
    radius_of_influence: int = 10000,
    resample_cache_dir: str = "",
    tif_compress: str = "NONE",
) -> None:
    """
    satpy 組み込み true_color コンポジットを使って RGBA GeoTIFF を出力する。
    ※ 初回実行時に pyspectral LUT のダウンロードが発生する場合があります。
    """
    print("[INFO] satpy 組み込み true_color をロード中...")
    t_load = time.perf_counter()
    scn.load(["true_color"])
    # local_scn = scn.resample(target_area, resampler=resampler)
    resample_kwargs = build_resample_kwargs(resampler, radius_of_influence, resample_cache_dir)
    print(f"[INFO] true_color resample 開始: resampler={resampler}, kwargs={resample_kwargs}")
    local_scn = scn.resample(target_area, resampler=resampler, **resample_kwargs)

    raw_tif = out_tif.with_suffix(".satpy_raw.tif")
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    local_scn.save_dataset(
        "true_color",
        filename=str(raw_tif),
        writer="geotiff",
        dtype=np.uint8,
        enhance=True,
        fill_value=None,
    )
    print(f"[TIME] satpy true_color 生成・保存: {time.perf_counter() - t_load:.2f}s")

    # ColorInterp と透過バンド構成を明示的に整形
    t_fix = time.perf_counter()
    with rasterio.open(raw_tif, "r") as src:
        profile = src.profile.copy()
        bands = src.read()
        count = src.count

    if count == 3:
        alpha = np.where(np.any(bands > 0, axis=0), 255, 0).astype(np.uint8)
        bands = np.vstack([bands, alpha[np.newaxis, ...]])
    elif count >= 4:
        bands = bands[:4]
    else:
        raise RuntimeError(f"予期しないバンド数です: count={count}")

    # profile.update(
    #     count=4,
    #     dtype=np.uint8,
    #     crs="EPSG:3857",
    #     compress="DEFLATE",
    #     tiled=True,
    #     blockxsize=256,
    #     blockysize=256,
    # )
    profile.update(
        count=4,
        dtype=np.uint8,
        crs="EPSG:3857",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    compress_upper = tif_compress.strip().upper()
    if compress_upper and compress_upper != "NONE":
        profile["compress"] = compress_upper
    else:
        profile.pop("compress", None)
    profile.pop("nodata", None)

    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(bands)
        dst.colorinterp = [
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha,
        ]
    raw_tif.unlink(missing_ok=True)
    print(f"[TIME] satpy true_color RGBA 整形: {time.perf_counter() - t_fix:.2f}s")
    print(f"[OK] satpy true_color GeoTIFF 出力完了: {out_tif}")


def compact_low_zoom_mbtiles_tiles(mbtiles_path: Path, max_compact_zoom: int, quality: int = 65) -> None:
    """
    低ズーム帯 (zoom_level <= max_compact_zoom) のタイルを WebP 低品質へ再圧縮して容量を削減する。
    ※ PMTiles v3 は単一タイル形式前提のため、対象タイルが PNG 形式の場合のみ再エンコードする。
    """
    if max_compact_zoom < 0:
        return
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(mbtiles_path))
    try:
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles WHERE zoom_level <= ?",
            (max_compact_zoom,),
        ).fetchall()
        updated = 0
        saved_bytes = 0
        for z, x, y, blob in rows:
            if not blob or not blob.startswith(b"\x89PNG"):
                continue
            with Image.open(io.BytesIO(blob)) as im:
                rgba = im.convert("RGBA")
                buf = io.BytesIO()
                rgba.save(buf, format="WEBP", quality=quality, method=4)
                new_blob = buf.getvalue()
            if len(new_blob) < len(blob):
                cur.execute(
                    "UPDATE tiles SET tile_data = ? WHERE zoom_level = ? AND tile_column = ? AND tile_row = ?",
                    (sqlite3.Binary(new_blob), z, x, y),
                )
                saved_bytes += len(blob) - len(new_blob)
                updated += 1
        conn.commit()
        if updated > 0:
            cur.execute("VACUUM")
            conn.commit()
        print(
            f"[TIME] 低ズーム軽量化 (z<={max_compact_zoom}, q={quality}): "
            f"{updated}枚更新, -{saved_bytes / (1024 * 1024):.2f} MiB ({time.perf_counter() - t0:.2f}s)"
        )
    finally:
        conn.close()


def inspect_and_update_mbtiles_metadata(
    mbtiles_path: Path,
    bounds_wgs84: tuple[float, float, float, float],
    name: str,
    description: str,
    attribution: str,
) -> tuple[int, int]:
    """MBTiles 内の実ズーム範囲を読み取り、メタデータを整える。"""
    conn = sqlite3.connect(str(mbtiles_path))
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT MIN(zoom_level), MAX(zoom_level) FROM tiles").fetchone()
        if not row or row[0] is None or row[1] is None:
            raise RuntimeError(f"MBTiles にタイルが格納されていません: {mbtiles_path}")
        actual_min = int(row[0])
        actual_max = int(row[1])

        lon_min, lat_min, lon_max, lat_max = bounds_wgs84
        updates = {
            "name": name,
            "description": description,
            "attribution": attribution,
            "type": "overlay",
            "minzoom": str(actual_min),
            "maxzoom": str(actual_max),
            "bounds": f"{lon_min:.6f},{lat_min:.6f},{lon_max:.6f},{lat_max:.6f}",
        }
        # GDAL 3.13+ が作る metadata テーブルに UNIQUE 制約が無い場合があるため、
        # ON CONFLICT ではなく DELETE + INSERT で安全に上書きする。
        for key, value in updates.items():
            # cur.execute(
            #     "INSERT INTO metadata (name, value) VALUES (?, ?) "
            #     "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
            #     (key, value),
            # )
            cur.execute("DELETE FROM metadata WHERE name = ?", (key,))
            cur.execute(
                "INSERT INTO metadata (name, value) VALUES (?, ?)",
                (key, value),
            )
        conn.commit()
        return actual_min, actual_max
    finally:
        conn.close()


# def convert_geotiff_to_pmtiles(
#     geotiff_path: Path,
#     mbtiles_path: Path,
#     pmtiles_path: Path,
#     bounds_wgs84: tuple[float, float, float, float],
#     min_zoom: int,
#     tile_format: str,
#     webp_quality: int,
#     name: str,
#     description: str,
#     attribution: str,
# ) -> tuple[int, int]:
def convert_geotiff_to_pmtiles(
    geotiff_path: Path,
    mbtiles_path: Path,
    pmtiles_path: Path,
    bounds_wgs84: tuple[float, float, float, float],
    min_zoom: int,
    tile_format: str,
    webp_quality: int,
    name: str,
    description: str,
    attribution: str,
    gdal_threads: str = "ALL_CPUS",
    gdal_cachemax_mb: int = 512,
    overview_resampling: str = "nearest",
    skip_verify: bool = False,
    compact_low_zoom: bool = False,
    compact_max_zoom: int = 6,
    compact_webp_quality: int = 65,
) -> tuple[int, int]:
    """GeoTIFF -> MBTiles (+ gdaladdo オーバービュー) -> PMTiles に変換する。"""
    mbtiles_path.parent.mkdir(parents=True, exist_ok=True)
    pmtiles_path.parent.mkdir(parents=True, exist_ok=True)
    mbtiles_path.unlink(missing_ok=True)
    pmtiles_path.unlink(missing_ok=True)

    fmt_upper = tile_format.upper()
    if fmt_upper not in ("PNG", "WEBP"):
        raise ValueError(f"未対応の tile_format です（透過保持のため PNG または WEBP のみ）: {tile_format}")

    # translate_cmd = [
    #     "gdal_translate",
    #     "-of",
    #     "MBTiles",
    #     "-co",
    #     f"TILE_FORMAT={fmt_upper}",
    #     "-co",
    #     "RESAMPLING=BILINEAR",
    #     "-co",
    #     "ZOOM_LEVEL_STRATEGY=UPPER",
    #     "-co",
    #     "TYPE=overlay",
    #     "-co",
    #     f"NAME={name}",
    #     "-co",
    #     f"DESCRIPTION={description}",
    # ]
    translate_cmd = [
        "gdal_translate",
        "--config",
        "GDAL_NUM_THREADS",
        str(gdal_threads),
        "--config",
        "GDAL_CACHEMAX",
        str(gdal_cachemax_mb),
        "-of",
        "MBTiles",
        "-co",
        f"TILE_FORMAT={fmt_upper}",
        "-co",
        "RESAMPLING=NEAREST",
        "-co",
        "ZOOM_LEVEL_STRATEGY=UPPER",
        "-co",
        "TYPE=overlay",
        "-co",
        f"NAME={name}",
        "-co",
        f"DESCRIPTION={description}",
    ]
    if fmt_upper == "WEBP":
        translate_cmd.extend(["-co", f"QUALITY={webp_quality}"])
    translate_cmd.extend([str(geotiff_path), str(mbtiles_path)])
    run_cmd(translate_cmd)

    # 実際に生成されたベースズームを確認し、min_zoom までのオーバービュー倍率を決定
    _, base_zoom = inspect_and_update_mbtiles_metadata(
        mbtiles_path, bounds_wgs84, name, description, attribution
    )
    print(f"[INFO] MBTiles ベースズーム確認: base_zoom={base_zoom}, 目標 min_zoom={min_zoom}")

    if base_zoom > min_zoom:
        levels = base_zoom - min_zoom
        factors = [str(2 ** i) for i in range(1, levels + 1)]
        # addo_cmd = ["gdaladdo", "-r", "bilinear", str(mbtiles_path), *factors]
        addo_cmd = [
            "gdaladdo",
            "--config",
            "GDAL_NUM_THREADS",
            str(gdal_threads),
            "--config",
            "GDAL_CACHEMAX",
            str(gdal_cachemax_mb),
            "-r",
            overview_resampling,
            str(mbtiles_path),
            *factors,
        ]
        run_cmd(addo_cmd)

    if compact_low_zoom and fmt_upper == "PNG":
        compact_low_zoom_mbtiles_tiles(
            mbtiles_path=mbtiles_path,
            max_compact_zoom=compact_max_zoom,
            quality=compact_webp_quality,
        )

    actual_min, actual_max = inspect_and_update_mbtiles_metadata(
        mbtiles_path, bounds_wgs84, name, description, attribution
    )
    print(f"[INFO] MBTiles 最終ズーム範囲: minzoom={actual_min}, maxzoom={actual_max}")

    # pmtiles CLI が既存ファイルでエラーにならないよう直前に削除済み
    run_cmd(["pmtiles", "convert", str(mbtiles_path), str(pmtiles_path)])
    run_cmd(["pmtiles", "show", str(pmtiles_path)])

    # pmtiles verify が利用可能なら整合性も確認
    # if shutil.which("pmtiles"):
    if (not skip_verify) and shutil.which("pmtiles"):
        t_verify = time.perf_counter()
        verify_proc = subprocess.run(
            ["pmtiles", "verify", str(pmtiles_path)],
            text=True,
            capture_output=True,
        )
        print(f"[TIME] pmtiles verify: {time.perf_counter() - t_verify:.2f}s")
        if verify_proc.returncode == 0:
            print(f"[OK] pmtiles verify 成功: {verify_proc.stdout.strip()}")
        else:
            print(
                f"[WARN] pmtiles verify が非ゼロ終了しました (exit={verify_proc.returncode}): "
                f"{verify_proc.stderr.strip()}",
                file=sys.stderr,
            )
    elif skip_verify:
        print("[INFO] --skip-verify 指定のため pmtiles verify をスキップしました。")

    return actual_min, actual_max


def main() -> int:
    t_total = time.perf_counter()
    parser = argparse.ArgumentParser(description="ひまわり9号 JP01 PMTiles ビルドスクリプト")
    parser.add_argument("--input-dir", default="work/raw")
    parser.add_argument("--tmp-dir", default="work/tmp")
    parser.add_argument("--out-dir", default="work/out")
    parser.add_argument(
        "--product-type",
        choices=["true_color", "vis_red", "vis_blue", "vis_green", "nir", "ir", "band"],
        default=os.environ.get("PRODUCT_TYPE", "true_color"),
    )
    parser.add_argument("--band", default=os.environ.get("BAND_ID", "B13"))
    parser.add_argument("--mode", choices=["simple_rgb", "satpy_true_color"], default=os.environ.get("RENDER_MODE", "simple_rgb"))
    # parser.add_argument("--resampler", choices=["bilinear", "nearest"], default=os.environ.get("RESAMPLER", "bilinear"))
    parser.add_argument("--resampler", choices=["bilinear", "nearest"], default=os.environ.get("RESAMPLER", "nearest"))
    parser.add_argument("--radius-of-influence", type=int, default=int(os.environ.get("RADIUS_OF_INFLUENCE", "10000")))
    parser.add_argument("--resample-cache-dir", default=os.environ.get("RESAMPLE_CACHE_DIR", ""))
    parser.add_argument("--tif-compress", choices=["none", "deflate", "lzw"], default=os.environ.get("TIF_COMPRESS", "none"))
    parser.add_argument("--gdal-threads", default=os.environ.get("GDAL_THREADS", "ALL_CPUS"))
    parser.add_argument("--gdal-cachemax-mb", type=int, default=int(os.environ.get("GDAL_CACHEMAX_MB", "512")))
    # parser.add_argument("--overview-resampling", choices=["bilinear", "average", "nearest"], default=os.environ.get("OVERVIEW_RESAMPLING", "bilinear"))
    parser.add_argument("--overview-resampling", choices=["bilinear", "average", "nearest"], default=os.environ.get("OVERVIEW_RESAMPLING", "nearest"))
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--compact-low-zoom", action="store_true", default=os.environ.get("COMPACT_LOW_ZOOM", "false").lower() == "true")
    parser.add_argument("--compact-max-zoom", type=int, default=int(os.environ.get("COMPACT_MAX_ZOOM", "6")))
    parser.add_argument("--compact-webp-quality", type=int, default=int(os.environ.get("COMPACT_WEBP_QUALITY", "65")))
    # parser.add_argument("--min-zoom", type=int, default=int(os.environ.get("MIN_ZOOM", "3")))
    parser.add_argument("--min-zoom", type=int, default=int(os.environ.get("MIN_ZOOM", "4")))
    # parser.add_argument("--max-zoom", type=int, default=int(os.environ.get("MAX_ZOOM", "8")))
    parser.add_argument("--max-zoom", type=int, default=int(os.environ.get("MAX_ZOOM", "0")))
    parser.add_argument("--tile-format", choices=["png", "webp"], default=os.environ.get("TILE_FORMAT", "png"))
    parser.add_argument("--webp-quality", type=int, default=int(os.environ.get("WEBP_QUALITY", "82")))
    parser.add_argument("--gamma", type=float, default=float(os.environ.get("GAMMA", "2.2")))
    parser.add_argument("--gain", type=float, default=float(os.environ.get("GAIN", "1.05")))
    parser.add_argument("--nir-green-weight", type=float, default=float(os.environ.get("NIR_GREEN_WEIGHT", "0.07")))
    parser.add_argument("--ir-min-k", type=float, default=float(os.environ.get("IR_MIN_K", "190.0")))
    parser.add_argument("--ir-max-k", type=float, default=float(os.environ.get("IR_MAX_K", "310.0")))
    parser.add_argument("--area-id", default=os.environ.get("AREA_ID", "JP01"))
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir = Path(args.out_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = input_dir / "manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = [str(Path(f)) for f in manifest["files"]]
        area_id = manifest.get("area_id", args.area_id)
        product_type = manifest.get("product_type", args.product_type)
        band_id = manifest.get("band_id") or PRODUCT_DEFAULT_BAND.get(product_type, args.band.upper())
        timestamp_compact = manifest["timestamp_compact"]
        slot_utc = manifest["slot_utc"]
        slot_jst = manifest["slot_jst"]
        solar_elev = manifest.get("solar_elevation_deg")
    else:
        matched = sorted(
            [
                str(p.resolve())
                for p in input_dir.iterdir()
                if p.is_file()
                and f"_{args.area_id}_" in p.name
                and (p.name.endswith(".DAT") or p.name.endswith(".DAT.bz2"))
            ]
        )
        if not matched:
            raise RuntimeError(f"{input_dir} に {args.area_id} の .DAT(.bz2) ファイルが見つかりません。")
        files = matched
        area_id = args.area_id
        product_type = args.product_type
        band_id = PRODUCT_DEFAULT_BAND.get(product_type, args.band.upper())
        now_utc = datetime.now(timezone.utc)
        timestamp_compact = now_utc.strftime("%Y%m%d%H%M")
        slot_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        slot_jst = now_utc.astimezone(JST).strftime("%Y-%m-%d %H:%M JST")
        solar_elev = None

    effective_max_zoom = resolve_max_zoom_for_band(product_type, band_id, args.max_zoom)
    if args.min_zoom > effective_max_zoom:
        raise ValueError(f"min_zoom ({args.min_zoom}) は max_zoom ({effective_max_zoom}) 以下にしてください。")

    print(f"[INFO] 読み込みファイル数: {len(files)} / product_type={product_type} / max_zoom={effective_max_zoom}")
    for f in files:
        print(f"  - {f}")

    t_scene = time.perf_counter()
    scn = Scene(reader="ahi_hsd", filenames=files)
    available = set(scn.available_dataset_names())
    if product_type == "true_color":
        ref_band = "B03" if "B03" in available else sorted(available)[0]
    else:
        target_band = band_id.upper()
        ref_band = target_band if target_band in available else sorted(available)[0]
    scn.load([ref_band])
    src_area = scn[ref_band].attrs["area"]
    print(f"[TIME] Scene 初期化・基準バンドメタ読込 ({ref_band}): {time.perf_counter() - t_scene:.2f}s")

    target_area, bounds_wgs84, extent_3857 = compute_target_mercator_area(
        src_area=src_area,
        area_id=area_id,
        max_zoom=effective_max_zoom,
    )

    tag = product_type if product_type != "band" else band_id.lower()
    geotiff_path = tmp_dir / f"himawari_{area_id.lower()}_{tag}_{timestamp_compact}.tif"
    mbtiles_path = tmp_dir / f"himawari_{area_id.lower()}_{tag}_{timestamp_compact}.mbtiles"
    output_filename = f"himawari_{area_id.lower()}_{tag}_{timestamp_compact}.pmtiles"
    pmtiles_path = out_dir / output_filename

    if product_type == "true_color":
        if args.mode == "simple_rgb":
            # render_simple_rgb_geotiff(
            #     scn=scn,
            #     target_area=target_area,
            #     extent_3857=extent_3857,
            #     out_tif=geotiff_path,
            #     resampler=args.resampler,
            #     gamma=args.gamma,
            #     gain=args.gain,
            #     nir_green_weight=args.nir_green_weight,
            # )
            render_simple_rgb_geotiff(
                scn=scn,
                target_area=target_area,
                extent_3857=extent_3857,
                out_tif=geotiff_path,
                resampler=args.resampler,
                gamma=args.gamma,
                gain=args.gain,
                nir_green_weight=args.nir_green_weight,
                radius_of_influence=args.radius_of_influence,
                resample_cache_dir=args.resample_cache_dir,
                tif_compress=args.tif_compress,
            )
        else:
            # render_satpy_true_color_geotiff(
            #     scn=scn,
            #     target_area=target_area,
            #     out_tif=geotiff_path,
            #     resampler=args.resampler,
            # )
            render_satpy_true_color_geotiff(
                scn=scn,
                target_area=target_area,
                out_tif=geotiff_path,
                resampler=args.resampler,
                radius_of_influence=args.radius_of_influence,
                resample_cache_dir=args.resample_cache_dir,
                tif_compress=args.tif_compress,
            )
    else:
        render_grayscale_band_geotiff(
            scn=scn,
            band_id=ref_band,
            target_area=target_area,
            extent_3857=extent_3857,
            out_tif=geotiff_path,
            resampler=args.resampler,
            gamma=args.gamma,
            gain=args.gain,
            radius_of_influence=args.radius_of_influence,
            resample_cache_dir=args.resample_cache_dir,
            tif_compress=args.tif_compress,
            ir_min_k=args.ir_min_k,
            ir_max_k=args.ir_max_k,
        )

    attribution = "Himawari-9 AHI (JMA / NOAA Open Data)"
    name = f"Himawari-9 {area_id} {tag.upper()}"
    description = f"Himawari-9 AHI {area_id} {tag.upper()} ({slot_jst})"

    # actual_min, actual_max = convert_geotiff_to_pmtiles(
    #     geotiff_path=geotiff_path,
    #     mbtiles_path=mbtiles_path,
    #     pmtiles_path=pmtiles_path,
    #     bounds_wgs84=bounds_wgs84,
    #     min_zoom=args.min_zoom,
    #     tile_format=args.tile_format,
    #     webp_quality=args.webp_quality,
    #     name=name,
    #     description=description,
    #     attribution=attribution,
    # )
    actual_min, actual_max = convert_geotiff_to_pmtiles(
        geotiff_path=geotiff_path,
        mbtiles_path=mbtiles_path,
        pmtiles_path=pmtiles_path,
        bounds_wgs84=bounds_wgs84,
        min_zoom=args.min_zoom,
        tile_format=args.tile_format,
        webp_quality=args.webp_quality,
        name=name,
        description=description,
        attribution=attribution,
        gdal_threads=args.gdal_threads,
        gdal_cachemax_mb=args.gdal_cachemax_mb,
        overview_resampling=args.overview_resampling,
        skip_verify=args.skip_verify,
        compact_low_zoom=args.compact_low_zoom,
        compact_max_zoom=args.compact_max_zoom,
        compact_webp_quality=args.compact_webp_quality,
    )

    file_size = pmtiles_path.stat().st_size
    meta = {
        "schema_version": 1,
        "slot_utc": slot_utc,
        "slot_jst": slot_jst,
        "timestamp_compact": timestamp_compact,
        "area_id": area_id,
        "product_type": product_type,
        "band_id": ref_band if product_type != "true_color" else "RGB",
        "grayscale": product_type != "true_color",
        "file": output_filename,
        "latest_alias": f"latest_{tag}.pmtiles" if product_type != "true_color" else "latest.pmtiles",
        "bounds_wgs84": [round(v, 6) for v in bounds_wgs84],
        "minzoom": actual_min,
        "maxzoom": actual_max,
        "tile_format": args.tile_format,
        "mode": args.mode,
        "solar_elevation_deg": solar_elev,
        "file_size_bytes": file_size,
        "attribution": attribution,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_filename = "latest.json" if product_type == "true_color" else f"latest_{tag}.json"
    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ディスク節約のため中間ファイル (.tif, .mbtiles) を即時削除
    if not args.keep_intermediate:
        geotiff_path.unlink(missing_ok=True)
        mbtiles_path.unlink(missing_ok=True)
        print("[INFO] 中間ファイル(.tif / .mbtiles)を削除しました。")

    print(
        f"[OK] PMTiles 生成完了: {pmtiles_path} ({file_size / (1024 * 1024):.2f} MiB), "
        f"zoom={actual_min}-{actual_max}"
    )
    print(f"[TIME] 合計ビルド時間: {time.perf_counter() - t_total:.2f}s")
    write_github_output(
        {
            "pmtiles_file": output_filename,
            "pmtiles_path": str(pmtiles_path),
            "meta_filename": meta_filename,
            "meta_path": str(meta_path),
            "latest_alias": meta["latest_alias"],
            "tag": tag,
            "file_size_bytes": str(file_size),
        }
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)