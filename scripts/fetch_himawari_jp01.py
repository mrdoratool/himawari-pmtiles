#!/usr/bin/env python3
"""
ひまわり9号 AHI JP01 (HSD .DAT.bz2) を AWS Open Data (認証不要) から自動取得するスクリプト。
"""

from __future__ import annotations

import argparse
import bz2
import json
import math
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

JST = timezone(timedelta(hours=9))

# PRODUCT_TYPE_BANDS = {
#     "true_color": ["B01", "B02", "B03", "B04"],
# }
PRODUCT_TYPE_BANDS: dict[str, list[str]] = {
    "true_color": ["B01", "B02", "B03", "B04"],
    "vis_red": ["B03"],
    "vis_blue": ["B01"],
    "vis_green": ["B02"],
    "nir": ["B04"],
    "ir": ["B13"],
    "band": ["B13"],
}

PRODUCT_TYPE_DEFAULT_MAX_ZOOM: dict[str, int] = {
    "true_color": 8,
    "vis_red": 8,
    "vis_blue": 7,
    "vis_green": 7,
    "nir": 7,
    "ir": 6,
    "band": 6,
}


def resolve_bands_for_product(product_type: str, custom_band: str, explicit_bands: str) -> tuple[list[str], int]:
    """product_type / custom_band から取得対象バンドと既定 max_zoom を決定する。"""
    ptype = product_type.strip().lower()
    if ptype == "band":
        b = custom_band.strip().upper()
        if not re.match(r"^B(0[1-9]|1[0-6])$", b):
            raise ValueError(f"--band の指定が不正です: '{custom_band}' (例: B03, B04, B13)")
        band_num = int(b[1:])
        if band_num == 3:
            default_max_zoom = 8
        elif band_num in (1, 2, 4):
            default_max_zoom = 7
        else:
            default_max_zoom = 6
        return [b], default_max_zoom

    if explicit_bands.strip():
        bands = [x.strip().upper() for x in explicit_bands.split(",") if x.strip()]
        default_max_zoom = PRODUCT_TYPE_DEFAULT_MAX_ZOOM.get(ptype, 8)
        return bands, default_max_zoom

    if ptype not in PRODUCT_TYPE_BANDS:
        raise ValueError(f"未対応の --product-type です: '{product_type}'")
    return list(PRODUCT_TYPE_BANDS[ptype]), PRODUCT_TYPE_DEFAULT_MAX_ZOOM[ptype]


def write_github_output(values: dict[str, str]) -> None:
    """GitHub Actions の $GITHUB_OUTPUT に値を追記する。"""
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


def calc_solar_elevation_deg(dt_utc: datetime, lat_deg: float, lon_deg: float) -> float:
    """指定UTC時刻・緯度経度における太陽高度角(度)を近似計算する。"""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    day_of_year = dt_utc.timetuple().tm_yday
    hour_utc = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    gamma = (2.0 * math.pi / 365.0) * (day_of_year - 1 + (hour_utc - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    true_solar_time = (hour_utc * 60.0 + eqtime + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = true_solar_time / 4.0 - 180.0
    if hour_angle_deg < -180.0:
        hour_angle_deg += 360.0

    lat_rad = math.radians(lat_deg)
    ha_rad = math.radians(hour_angle_deg)
    sin_elev = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    )
    sin_elev = max(-1.0, min(1.0, sin_elev))
    return math.degrees(math.asin(sin_elev))


def parse_target_datetime(raw: str) -> datetime:
    """YYYYMMDDHHMM / YYYYMMDD_HHMM / ISO8601(UTC) を datetime(UTC) に変換する。"""
    cleaned = raw.strip().replace("_", "").replace("-", "").replace(":", "").replace("T", "").replace("Z", "")
    if len(cleaned) != 12 or not cleaned.isdigit():
        raise ValueError(
            f"target_datetime の形式が不正です: '{raw}' (例: 202612230300 または 20261223_0300)"
        )
    return datetime.strptime(cleaned, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)


def parse_band_from_filename(filename: str, area_id: str) -> str | None:
    """HSD ファイル名からバンド名 (B01〜B16) を抽出する。"""
    pattern = re.compile(
        rf"^HS_H0[89]_\d{{8}}_\d{{4}}_(B\d{{2}})_{re.escape(area_id)}_R\d{{2}}_S\d{{4}}\.DAT(?:\.bz2)?$"
    )
    m = pattern.match(filename)
    return m.group(1) if m else None


def fetch_last_deployed_slot(latest_json_url: str, timeout: int = 10) -> str | None:
    """公開中 latest.json の timestamp_compact を取得する。未配置なら None。"""
    sep = "&" if "?" in latest_json_url else "?"
    url = f"{latest_json_url}{sep}_t={int(datetime.now(timezone.utc).timestamp())}"
    req = urllib.request.Request(url, headers={"User-Agent": "himawari-pmtiles-ci/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            slot = payload.get("timestamp_compact")
            return str(slot) if slot else None
    except urllib.error.HTTPError as e:
        print(f"[INFO] latest.json 取得スキップ (HTTP {e.code}): {latest_json_url}")
        return None
    except Exception as e:
        print(f"[INFO] latest.json 参照失敗のため新規ビルド続行: {e}")
        return None


def list_common_prefixes(s3_client, bucket: str, prefix: str) -> list[str]:
    """Delimiter='/' で直下のサブプレフィックス一覧を全件返す。"""
    paginator = s3_client.get_paginator("list_objects_v2")
    results: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            results.append(cp["Prefix"])
    return results


def list_objects_in_prefix(s3_client, bucket: str, prefix: str) -> list[str]:
    """指定プレフィックス配下のオブジェクトキーを全件返す。"""
    paginator = s3_client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def find_slot_objects(
    s3_client,
    bucket: str,
    prefix: str,
    area_id: str,
    required_bands: list[str],
    allow_optional_b04: bool = False,
) -> tuple[dict[str, list[str]], list[str]]:
    """指定スロットディレクトリから必要バンドのキーを抽出する。"""
    keys = list_objects_in_prefix(s3_client, bucket, prefix)
    found: dict[str, list[str]] = {}
    for key in keys:
        name = Path(key).name
        band = parse_band_from_filename(name, area_id)
        if band and band in required_bands:
            found.setdefault(band, []).append(key)
    # true_color の場合、B04 は任意（無ければ B01/B02/B03 で続行して取得失敗を防ぐ）
    effective_required = [
        b for b in required_bands if not (allow_optional_b04 and b == "B04")
    ]
    missing = [b for b in effective_required if b not in found]
    return found, missing


def select_best_slot(
    s3_client,
    bucket: str,
    product_prefix: str,
    area_id: str,
    required_bands: list[str],
    target_dt: datetime | None,
    lookback_hours: int,
    min_solar_elevation: float,
    ref_lat: float,
    ref_lon: float,
    allow_optional_b04: bool = False,
) -> tuple[datetime, dict[str, list[str]], float, str]:
    """条件を満たす最新スロットを返す。"""
    base_prefix = product_prefix.strip("/")

    if target_dt is not None:
        slot_prefix = f"{base_prefix}/{target_dt:%Y}/{target_dt:%m}/{target_dt:%d}/{target_dt:%H%M}/"
        found, missing = find_slot_objects(
            s3_client, bucket, slot_prefix, area_id, required_bands, allow_optional_b04=allow_optional_b04
        )
        if missing:
            raise RuntimeError(
                f"指定スロット {slot_prefix} に必要バンドが不足しています: missing={missing}, found={sorted(found.keys())}"
            )
        elev = calc_solar_elevation_deg(target_dt, ref_lat, ref_lon)
        return target_dt, found, elev, slot_prefix

    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc - timedelta(hours=lookback_hours)

    # 探索対象日(UTC)を新しい順に列挙
    date_candidates = []
    d = now_utc.date()
    while d >= cutoff_utc.date():
        date_candidates.append(d)
        d -= timedelta(days=1)

    total_prefixes_seen = 0
    for day in date_candidates:
        day_prefix = f"{base_prefix}/{day:%Y}/{day:%m}/{day:%d}/"
        hhmm_prefixes = sorted(list_common_prefixes(s3_client, bucket, day_prefix), reverse=True)
        total_prefixes_seen += len(hhmm_prefixes)

        for slot_prefix in hhmm_prefixes:
            hhmm = slot_prefix.rstrip("/").split("/")[-1]
            if len(hhmm) != 4 or not hhmm.isdigit():
                continue
            slot_dt = datetime(day.year, day.month, day.day, int(hhmm[:2]), int(hhmm[2:]), tzinfo=timezone.utc)
            if slot_dt > now_utc + timedelta(minutes=5):
                continue
            if slot_dt < cutoff_utc:
                continue

            elev = calc_solar_elevation_deg(slot_dt, ref_lat, ref_lon)
            if min_solar_elevation > 0.0 and elev < min_solar_elevation:
                continue

            found, missing = find_slot_objects(
                s3_client, bucket, slot_prefix, area_id, required_bands, allow_optional_b04=allow_optional_b04
            )
            if not missing:
                print(
                    f"[INFO] 採用スロット: {slot_dt:%Y-%m-%d %H:%M} UTC "
                    f"({slot_dt.astimezone(JST):%Y-%m-%d %H:%M} JST), "
                    f"太陽高度={elev:.1f}deg, bands={sorted(found.keys())}"
                )
                return slot_dt, found, elev, slot_prefix

            print(
                f"[SKIP] {slot_prefix}: バンド不足 missing={missing} (found={sorted(found.keys())})"
            )

    if total_prefixes_seen == 0:
        top_prefixes = list_common_prefixes(s3_client, bucket, "")
        raise RuntimeError(
            f"s3://{bucket}/{base_prefix}/ 配下にスロットが見つかりませんでした。\n"
            f"バケット直下のプレフィックス一覧: {top_prefixes}\n"
            "AHI-L1b-Japan が提供されていない場合、別の取得元または AHI-L1b-FLDK からの切り出しが必要です。"
        )

    raise RuntimeError(
        f"過去 {lookback_hours} 時間以内に条件（area={area_id}, bands={required_bands}, "
        f"太陽高度>={min_solar_elevation}deg）を満たすスロットが見つかりませんでした。"
    )


def download_and_decompress(
    s3_client,
    bucket: str,
    keys_by_band: dict[str, list[str]],
    out_dir: Path,
) -> tuple[list[str], list[str]]:
    """S3 からダウンロードし、.bz2 の場合は展開して元 .bz2 を削除する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    local_files: list[str] = []
    source_keys: list[str] = []

    for band in sorted(keys_by_band.keys()):
        for key in sorted(keys_by_band[band]):
            filename = Path(key).name
            dest_path = out_dir / filename
            print(f"[DL] s3://{bucket}/{key} -> {dest_path}")
            s3_client.download_file(bucket, key, str(dest_path))
            source_keys.append(key)

            if dest_path.suffix == ".bz2":
                extracted_path = dest_path.with_suffix("")
                print(f"[BZ2] 展開中: {dest_path.name} -> {extracted_path.name}")
                with bz2.open(dest_path, "rb") as src, open(extracted_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                dest_path.unlink()
                local_files.append(str(extracted_path.resolve()))
            else:
                local_files.append(str(dest_path.resolve()))

    return local_files, source_keys


def main() -> int:
    parser = argparse.ArgumentParser(description="ひまわり9号 AHI JP01 元データ(.DAT)自動取得")
    parser.add_argument("--bucket", default=os.environ.get("S3_BUCKET", "noaa-himawari9"))
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    parser.add_argument("--product-prefix", default=os.environ.get("S3_PRODUCT_PREFIX", "AHI-L1b-Japan"))
    parser.add_argument("--area-id", default=os.environ.get("AREA_ID", "JP01"))
    parser.add_argument(
        "--product-type",
        choices=["true_color", "vis_red", "vis_blue", "vis_green", "nir", "ir", "band"],
        default=os.environ.get("PRODUCT_TYPE", "true_color"),
        help="取得種別 (true_color / vis_red / vis_blue / vis_green / nir / ir / band)",
    )
    parser.add_argument(
        "--band",
        default=os.environ.get("BAND_ID", "B13"),
        help="--product-type band 時のバンド指定 (B01〜B16)",
    )
    # parser.add_argument(
    #     "--bands",
    #     default=os.environ.get("REQUIRED_BANDS", "B01,B02,B03,B04"),
    #     help="カンマ区切りバンド指定 (例: B01,B02,B03 または B01,B02,B03,B04)",
    # )
    parser.add_argument(
        "--bands",
        default=os.environ.get("REQUIRED_BANDS", ""),
        help="カンマ区切りバンド指定（明示指定時のみ --product-type より優先）",
    )
    parser.add_argument("--out-dir", default="work/raw")
    parser.add_argument("--target-datetime", default=os.environ.get("TARGET_DATETIME", ""))
    parser.add_argument("--lookback-hours", type=int, default=int(os.environ.get("LOOKBACK_HOURS", "24")))
    parser.add_argument("--min-solar-elevation", type=float, default=float(os.environ.get("MIN_SOLAR_ELEVATION", "5.0")))
    parser.add_argument("--ref-lat", type=float, default=float(os.environ.get("REF_LAT", "35.68")))
    parser.add_argument("--ref-lon", type=float, default=float(os.environ.get("REF_LON", "139.77")))
    parser.add_argument("--skip-if-same-slot-url", default=os.environ.get("SKIP_IF_SAME_SLOT_URL", ""))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # required_bands = [b.strip().upper() for b in args.bands.split(",") if b.strip()]
    # if not required_bands:
    #     raise ValueError("--bands が空です。")
    required_bands, default_max_zoom = resolve_bands_for_product(
        product_type=args.product_type,
        custom_band=args.band,
        explicit_bands=args.bands,
    )
    if not required_bands:
        raise ValueError("取得対象バンドが空です。")

    # 赤外・単バンドは夜間も取得できるよう、明示指定がない限り太陽高度しきい値を 0 にする
    effective_min_solar_elev = args.min_solar_elevation
    if args.product_type in ("ir", "band") and "MIN_SOLAR_ELEVATION" not in os.environ and args.min_solar_elevation == 5.0:
        band_num = int(required_bands[0][1:]) if args.product_type == "band" and required_bands[0].startswith("B") else 13
        if args.product_type == "ir" or band_num >= 5:
            effective_min_solar_elev = 0.0

    allow_optional_b04 = args.product_type == "true_color" and not args.bands.strip()

    target_dt = parse_target_datetime(args.target_datetime) if args.target_datetime.strip() else None

    s3_client = boto3.client(
        "s3",
        region_name=args.region,
        config=Config(signature_version=UNSIGNED, retries={"max_attempts": 5, "mode": "standard"}),
    )

    slot_dt, found_keys, solar_elev, slot_prefix = select_best_slot(
        s3_client=s3_client,
        bucket=args.bucket,
        product_prefix=args.product_prefix,
        area_id=args.area_id,
        required_bands=required_bands,
        target_dt=target_dt,
        lookback_hours=args.lookback_hours,
        min_solar_elevation=effective_min_solar_elev,
        ref_lat=args.ref_lat,
        ref_lon=args.ref_lon,
        allow_optional_b04=allow_optional_b04,
    )

    timestamp_compact = slot_dt.strftime("%Y%m%d%H%M")

    # 既存公開中 latest.json と同一スロットならビルド自体をスキップして節約
    if not args.force and args.skip_if_same_slot_url.strip():
        last_slot = fetch_last_deployed_slot(args.skip_if_same_slot_url.strip())
        if last_slot == timestamp_compact:
            print(f"[INFO] 公開中スロット ({last_slot}) と同一のため、ダウンロード・変換をスキップします。")
            write_github_output(
                {
                    "has_data": "true",
                    "skip_same_slot": "true",
                    "timestamp_compact": timestamp_compact,
                }
            )
            return 0

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    local_files, source_keys = download_and_decompress(s3_client, args.bucket, found_keys, out_dir)

    manifest = {
        "bucket": args.bucket,
        "region": args.region,
        "product_prefix": args.product_prefix,
        "slot_prefix": slot_prefix,
        "area_id": args.area_id,
        "product_type": args.product_type,
        "band_id": required_bands[0] if len(required_bands) == 1 else "",
        "recommended_max_zoom": default_max_zoom,
        "bands": sorted(found_keys.keys()),
        "slot_utc": slot_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slot_jst": slot_dt.astimezone(JST).strftime("%Y-%m-%d %H:%M JST"),
        "timestamp_compact": timestamp_compact,
        "solar_elevation_deg": round(solar_elev, 2),
        "source_keys": source_keys,
        "files": local_files,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] manifest 出力完了: {manifest_path}")

    write_github_output(
        {
            "has_data": "true",
            "skip_same_slot": "false",
            "timestamp_compact": timestamp_compact,
            "slot_utc": manifest["slot_utc"],
            "slot_jst": manifest["slot_jst"],
            "recommended_max_zoom": str(default_max_zoom),
        }
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)