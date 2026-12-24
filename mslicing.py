# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import math
import json
import trimesh
from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely.ops import linemerge
import tempfile
import plotly.graph_objects as go
from typing import List, Tuple, Optional, Dict, Any
from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import csv
import requests
from datetime import datetime, date
import socket
import urllib.parse

# =========================
# App basics
# =========================
st.set_page_config(page_title="3DCP 슬라이서", layout="wide")

# ── 전역 CSS ──
st.markdown(
    '''
    <style>
    footer {visibility: hidden;}
    [data-testid="stFooter"] {visibility: hidden;}
    [data-testid="stDecoration"] {visibility: hidden;}

    .block-container { padding-top: 2.0rem; }
    .stTabs { margin-top: 1.0rem !important; padding-top: 0.2rem !important; }
    .stTabs { overflow: hidden !important; }
    .stTabs [data-baseweb="tab-list"] {
      margin-top: 0.6rem !important;
      display: grid !important;
      grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
      gap: 0.35rem !important;
      width: 100% !important;
      align-items: stretch !important;
      overflow: hidden !important;
    }
    .stTabs [data-baseweb="tab"] {
      width: 100% !important;
      max-width: 100% !important;
      min-width: 0 !important;
      height: auto !important;
      min-height: 48px !important;
      white-space: normal !important;
      word-break: break-word !important;
      overflow-wrap: normal !important;
      text-align: center !important;
      line-height: 1.2 !important;
      padding: 0.5rem 0.55rem !important;
      display: flex !important;
      align-items: center !important;
      justify-content: center !important;
      overflow: hidden !important;
      box-sizing: border-box !important;
    }
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span,
    .stTabs [data-baseweb="tab"] div {
      white-space: normal !important;
      word-break: break-word !important;
      overflow-wrap: normal !important;
      margin: 0 !important;
      line-height: 1.2 !important;
      text-align: center !important;
      max-width: 100% !important;
    }
    @media (max-width: 1200px) {
      .stTabs [data-baseweb="tab-list"] {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
      }
    }
    @media (max-width: 760px) {
      .stTabs [data-baseweb="tab-list"] {
        grid-template-columns: minmax(0, 1fr) !important;
      }
    }

    .left-panel-scroll {
      position: sticky;
      top: 2.0rem;
      max-height: calc(100vh - 2rem);
      overflow-y: auto;
      overflow-x: hidden;
      padding-right: 8px;
      scrollbar-gutter: stable;
      min-height: 0;
    }
    .left-panel-scroll::-webkit-scrollbar,
    .right-panel::-webkit-scrollbar {
      width: 10px;
      height: 10px;
    }
    .left-panel-scroll::-webkit-scrollbar-thumb,
    .right-panel::-webkit-scrollbar-thumb {
      background: #c8c8c8;
      border-radius: 999px;
      border: 2px solid transparent;
      background-clip: padding-box;
    }
    .left-panel-scroll::-webkit-scrollbar-track,
    .right-panel::-webkit-scrollbar-track {
      background: #f3f3f3;
      border-radius: 999px;
    }
    .center-panel-scroll {
      position: sticky;
      top: 2.0rem;
      max-height: calc(100vh - 2rem);
      overflow-y: auto;
      overflow-x: hidden;
      min-height: 0;
      scrollbar-gutter: stable;
      padding-right: 4px;
    }
    .center-panel-scroll::-webkit-scrollbar {
      width: 10px;
      height: 10px;
    }
    .center-panel-scroll::-webkit-scrollbar-thumb {
      background: #c8c8c8;
      border-radius: 999px;
      border: 2px solid transparent;
      background-clip: padding-box;
    }
    .center-panel-scroll::-webkit-scrollbar-track {
      background: #f3f3f3;
      border-radius: 999px;
    }
    .right-panel {
      position: sticky;
      top: 2.0rem;
      max-height: calc(100vh - 2rem);
      overflow-y: auto;
      border-left: 1px solid #e6e6e6;
      padding-left: 12px;
      background: white;
      scrollbar-gutter: stable;
    }

    .sidebar-title {
      margin: 0.25rem 0 0.6rem 0;
      font-size: 1.5rem;
      font-weight: 700;
      line-height: 1.2;
    }

    .dims-block {
      white-space: pre-line;
      line-height: 1.3;
      font-variant-numeric: tabular-nums;
    }
    </style>
    ''',
    unsafe_allow_html=True
)

st.sidebar.markdown("<div class='sidebar-title'>3DCP 슬라이서</div>", unsafe_allow_html=True)

EXTRUSION_K = 0.05

# 색상 팔레트
PATH_COLOR_DEFAULT = "#222222"
PATH_COLOR_LIGHT   = "#D0D0D0"
OFFSET_DARK_GRAY   = "#444444"
CAP_COLOR          = "rgba(220,0,0,0.95)"

def clamp(v, lo, hi):
    try:
        return lo if v < lo else hi if v > hi else v
    except Exception:
        return lo

# =========================
# Helpers (연산 로직)
# =========================

def get_request_headers() -> dict:
    try:
        return dict(st.context.headers)
    except Exception:
        return {}


def lookup_ip_geo(ip: str) -> dict:
    if not ip:
        return {}
    try:
        r = requests.get(f"http://ip-api.com/json/{ip}?fields=status,country,regionName,city,timezone,isp,query", timeout=3)
        if r.ok:
            data = r.json()
            if data.get("status") == "success":
                return {
                    "country": data.get("country", ""),
                    "region": data.get("regionName", ""),
                    "city": data.get("city", ""),
                    "timezone": data.get("timezone", ""),
                    "isp": data.get("isp", ""),
                    "query": data.get("query", ip),
                }
    except Exception:
        pass
    return {}


def save_access_log():
    if st.session_state.get("access_logged", False):
        return

    try:
        import os

        log_dir = "/var/data"
        if not os.path.exists(log_dir):
            log_dir = "./data"
            os.makedirs(log_dir, exist_ok=True)

        log_path = os.path.join(log_dir, "access_log.csv")
        file_exists = os.path.exists(log_path)

        headers = get_request_headers()
        forwarded_for = headers.get("X-Forwarded-For", "") or headers.get("x-forwarded-for", "")
        real_ip = headers.get("X-Real-Ip", "") or headers.get("x-real-ip", "")
        remote_ip = forwarded_for.split(",")[0].strip() if forwarded_for else real_ip
        ua = headers.get("User-Agent", "") or headers.get("user-agent", "")
        ref = headers.get("Referer", "") or headers.get("referer", "")
        origin = headers.get("Origin", "") or headers.get("origin", "")
        lang = headers.get("Accept-Language", "") or headers.get("accept-language", "")
        host = headers.get("Host", "") or headers.get("host", "")

        geo = lookup_ip_geo(remote_ip)
        now = datetime.now(ZoneInfo("Asia/Seoul"))

        with open(log_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "Timestamp",
                    "IP",
                    "Country",
                    "Region",
                    "City",
                    "Timezone",
                    "ISP",
                    "X-Forwarded-For",
                    "X-Real-Ip",
                    "Host",
                    "User-Agent",
                    "Referer",
                    "Origin",
                    "Accept-Language",
                ])
            writer.writerow([
                now.strftime("%Y-%m-%d %H:%M"),
                geo.get("query", remote_ip),
                geo.get("country", ""),
                geo.get("region", ""),
                geo.get("city", ""),
                geo.get("timezone", ""),
                geo.get("isp", ""),
                forwarded_for,
                real_ip,
                host,
                ua,
                ref,
                origin,
                lang,
            ])

        st.session_state.access_logged = True
    except Exception:
        pass


save_access_log()

def _build_polygons_from_segments(segments):
    from shapely.geometry import Polygon, LineString
    from shapely.ops import polygonize, unary_union
    import numpy as np

    lines = []
    for seg3d in segments:
        xy = seg3d[:, :2]
        if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
            xy = np.vstack([xy, xy[0]])
        if len(xy) >= 2:
            lines.append(LineString(xy))

    # Node the lines to fix any intersection/touching issues
    noded_lines = unary_union(lines)

    # Extract polygons from the noded lines
    polys = list(polygonize(noded_lines))

    merged = unary_union(polys)

    if merged.is_empty:
        return []

    if merged.geom_type == 'Polygon':
        return [merged]
    elif merged.geom_type == 'MultiPolygon':
        return list(merged.geoms)

    return []


def _extrude_robust_dense(poly, height):
    import numpy as np
    import trimesh
    from shapely.geometry import Polygon, LineString
    from shapely.ops import triangulate

    # 1. 맵박스 엔진이 있으면 그것을 최우선으로 사용
    try:
        clean_poly = poly.buffer(0)
        return trimesh.creation.extrude_polygon(clean_poly, height=height)
    except Exception:
        pass

    # 2. 엔진이 없을 경우 Shapely 삼각분할을 이용한 강제 뚜껑 생성
    def densify_line(coords, max_dist=2.0):
        dense_pts = []
        for i in range(len(coords)-1):
            p1 = np.array(coords[i])
            p2 = np.array(coords[i+1])
            dist = np.linalg.norm(p2 - p1)
            num_segs = max(1, int(np.ceil(dist / max_dist)))
            for j in range(num_segs):
                dense_pts.append(tuple(p1 + (p2 - p1) * (j / num_segs)))
        return dense_pts

    # 외곽선과 구멍을 촘촘하게 분할
    dense_ext = densify_line(list(poly.exterior.coords))
    dense_holes = [densify_line(list(interior.coords)) for interior in poly.interiors]

    # 조밀한 점들로 임시 폴리곤 생성
    dense_poly = Polygon(shell=dense_ext, holes=dense_holes)
    if not dense_poly.is_valid:
        dense_poly = dense_poly.buffer(0)

    vertices = []
    faces = []

    # 1. 수직 외벽 생성
    def _add_ring_walls(coords):
        n = len(coords)
        if n < 2: return
        start_idx = len(vertices)
        for pt in coords: vertices.append([pt[0], pt[1], 0.0])
        for pt in coords: vertices.append([pt[0], pt[1], height])
        for i in range(n):
            next_i = (i + 1) % n
            b1, b2 = start_idx + i, start_idx + next_i
            t1, t2 = start_idx + n + i, start_idx + n + next_i
            faces.extend([[b1, b2, t1], [t1, b2, t2]])

    _add_ring_walls(dense_ext)
    for hole in dense_holes:
        _add_ring_walls(hole)

    # 2. 뚜껑 생성 (Shapely Triangulate)
    try:
        # Shapely의 GEOS 엔진은 에러 없이 강력하게 삼각분할을 수행합니다.
        tris = triangulate(dense_poly)

        # 다각형 내부에 있는 삼각형만 필터링
        valid_tris = [t for t in tris if dense_poly.covers(t.centroid)]

        if valid_tris:
            cap_vertices = []
            vertex_map = {}
            cap_faces = []

            for t in valid_tris:
                coords = list(t.exterior.coords)[:-1]
                face_idx = []
                for pt in coords:
                    pt_tuple = (round(pt[0], 4), round(pt[1], 4))
                    if pt_tuple not in vertex_map:
                        vertex_map[pt_tuple] = len(cap_vertices)
                        cap_vertices.append([pt[0], pt[1]])
                    face_idx.append(vertex_map[pt_tuple])

                # 법선 계산을 위한 2D 외적 (Numpy 2.0 호환성 해결)
                p1, p2, p3 = cap_vertices[face_idx[0]], cap_vertices[face_idx[1]], cap_vertices[face_idx[2]]
                cp = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

                if cp < 0:
                    cap_faces.append([face_idx[0], face_idx[2], face_idx[1]])
                else:
                    cap_faces.append([face_idx[0], face_idx[1], face_idx[2]])

            if cap_faces:
                # 바닥 뚜껑 (법선 아래)
                start_bot = len(vertices)
                for pt in cap_vertices: vertices.append([pt[0], pt[1], 0.0])
                for f in cap_faces: faces.append([start_bot + f[0], start_bot + f[2], start_bot + f[1]])

                # 천장 뚜껑 (법선 위)
                start_top = len(vertices)
                for pt in cap_vertices: vertices.append([pt[0], pt[1], height])
                for f in cap_faces: faces.append([start_top + f[0], start_top + f[1], start_top + f[2]])

    except Exception as e:
        import streamlit as st
        st.error(f"뚜껑 생성 중 오류 발생: {e}")

    if not vertices: return None
    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
    mesh.fix_normals() # 상용 뷰어 호환성을 위한 법선 재정렬
    return mesh

def ensure_open_ring(segment: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    seg = np.asarray(segment, dtype=float)
    if len(seg) >= 2 and np.linalg.norm(seg[0, :2] - seg[-1, :2]) <= tol:
        return seg[:-1]
    return seg

def trim_closed_ring_tail(segment: np.ndarray, trim_distance: float) -> np.ndarray:
    pts = np.asarray(segment, dtype=float)
    if len(pts) < 2 or trim_distance <= 0:
        return ensure_open_ring(pts)

    ring = ensure_open_ring(pts)
    n = len(ring)
    if n < 2:
        return ring

    lens = []
    for i in range(n):
        p = ring[i]
        q = ring[(i + 1) % n]
        lens.append(float(np.linalg.norm((q - p)[:2])))
    total = float(sum(lens))
    if total <= trim_distance:
        return ring

    target = total - trim_distance
    acc = 0.0
    out = [ring[0].copy()]
    i = 0
    while i < n and acc + lens[i] < target:
        acc += lens[i]
        out.append(ring[(i + 1) % n].copy())
        i += 1

    p = ring[i]; q = ring[(i + 1) % n]; d = lens[i]
    cut = p + ((target - acc) / d) * (q - p) if d > 0 else p.copy()
    out.append(cut)
    return np.asarray(out, dtype=float)


def resample_closed_segment_uniform(segment: np.ndarray, spacing: float) -> np.ndarray:
    pts = np.asarray(segment, dtype=float)
    if pts.ndim != 2 or len(pts) < 3 or spacing <= 0:
        return pts

    if pts.shape[1] < 3:
        pts = np.c_[pts[:, :2], np.zeros(len(pts), dtype=float)]

    if np.linalg.norm(pts[0, :2] - pts[-1, :2]) > 1e-9:
        pts = np.vstack([pts, pts[0]])

    s = _poly_arclen_s_xy(pts)
    total = float(s[-1])
    if total <= 1e-9:
        return pts

    step = max(float(spacing), 1e-6)
    count = max(8, int(np.ceil(total / step)))
    s_targets = np.linspace(0.0, total, count + 1)

    out = _resample_polyline_by_s(pts, s_targets)

    if np.linalg.norm(out[0, :2] - out[-1, :2]) > 1e-9:
        out = np.vstack([out, out[0]])

    return out

def simplify_segment(segment: np.ndarray, mindist: float, corner_angle_deg: float = 18.0) -> np.ndarray:
    """
    [3DCP 기하 적응형 정밀 세그먼트 생성기 - 최종 검증본]
    1. 직선 벽체(L-Corner, Square, Star의 직선부 등):
       - 꼭짓점 간격이 아무리 길어도(예: 1000mm, 500mm) 중간에 강제로 점을 찍지 않고 양 끝점만 보존합니다.
    2. 순수 곡선 구간(Model 5 원형 가변 원통, S-Curve 곡면부 등):
       - 설정한 간격(mindist = 5mm, 10mm, 20mm, 22mm)에 맞춰 정밀하게 등간격으로 분할(Resampling)합니다.
    3. 급격한 코너(Sharp Corner):
       - 방향 전환각이 큰 특징점은 왜곡 없이 100% 원형 그대로 보존합니다.
    """
    pts = np.asarray(segment, dtype=float)
    if len(pts) <= 2 or mindist <= 0:
        return pts

    # 0.2mm 미만 미세 중복점 제거
    cleaned = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p[:2] - cleaned[-1][:2]) > 0.2:
            cleaned.append(p)
    pts = np.asarray(cleaned, dtype=float)
    if len(pts) <= 2:
        return pts

    is_closed = bool(np.linalg.norm(pts[0][:2] - pts[-1][:2]) < 1e-3)
    ring = pts[:-1] if (is_closed and len(pts) > 2) else pts
    N = len(ring)
    if N < 3:
        return pts

    # 각 정점의 변곡각도(도) 계산
    angles = []
    for i in range(N):
        p_prev = ring[(i - 1) % N] if is_closed else (ring[i - 1] if i > 0 else ring[i])
        p_curr = ring[i]
        p_next = ring[(i + 1) % N] if is_closed else (ring[i + 1] if i < N - 1 else ring[i])

        v1 = p_curr[:2] - p_prev[:2]
        v2 = p_next[:2] - p_curr[:2]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            ang = float(np.degrees(np.arccos(cos_a)))
        else:
            ang = 0.0
        angles.append(ang)
    angles = np.asarray(angles)

    corner_mask = (angles >= corner_angle_deg)

    # (A) 전체가 매끄러운 곡선인 경우 (예: Model 5 원형 가변 실린더, 코너가 없는 원호 등):
    if not np.any(corner_mask):
        diffs = pts[1:] - pts[:-1]
        lens = np.linalg.norm(diffs[:, :2], axis=1)
        total_len = float(np.sum(lens))
        n_segs = max(3, int(np.round(total_len / float(mindist))))
        targets = np.linspace(0.0, total_len, n_segs + 1)
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        out = []
        k = 0
        for s in targets:
            while k < len(lens) - 1 and cum[k + 1] < s:
                k += 1
            ratio = (s - cum[k]) / lens[k] if lens[k] > 1e-9 else 0.0
            out.append(pts[k] + np.clip(ratio, 0.0, 1.0) * (pts[k + 1] - pts[k]))
        out = np.asarray(out, dtype=float)
        if is_closed and len(out) >= 2:
            out[-1] = out[0]
        return out

    # (B) 코너와 직선 벽체가 존재하는 일반 형상 (L-Corner, Star, S-Curve 복합 등):
    corner_indices = np.where(corner_mask)[0].tolist()
    if 0 not in corner_indices:
        corner_indices.insert(0, 0)
    if not is_closed and (N - 1) not in corner_indices:
        corner_indices.append(N - 1)
    corner_indices = sorted(list(set(corner_indices)))

    num_sections = len(corner_indices) if is_closed else (len(corner_indices) - 1)
    resampled = [pts[corner_indices[0]]]

    for s_idx in range(num_sections):
        c1 = corner_indices[s_idx]
        c2 = corner_indices[(s_idx + 1) % len(corner_indices)] if is_closed else corner_indices[s_idx + 1]

        if c2 > c1:
            sub = pts[c1:c2 + 1]
        else:
            sub = np.vstack([pts[c1:], pts[:c2 + 1]])

        sub_diffs = sub[1:] - sub[:-1]
        sub_lens = np.linalg.norm(sub_diffs[:, :2], axis=1)
        sub_total = float(np.sum(sub_lens))
        chord_len = float(np.linalg.norm(sub[-1][:2] - sub[0][:2]))

        # 직선 벽체 판정: 
        # 점이 2개뿐이거나, 현(Chord)의 길이와 총 경로 길이가 0.2% 미만으로 일치하는 경우
        is_straight_wall = (len(sub) <= 2) or (chord_len > 1e-4 and abs(sub_total - chord_len) / chord_len < 0.002)

        if is_straight_wall:
            # [직선 벽체]: 절대로 중간 점을 추가하지 않고 끝 꼭짓점만 보존!
            end_pt = sub[-1]
            if np.linalg.norm(resampled[-1][:2] - end_pt[:2]) > 0.3:
                resampled.append(end_pt)
        else:
            # [곡선 구간]: mindist 간격으로 정밀 분할
            n_sub_segs = max(1, int(np.round(sub_total / float(mindist))))
            t_s = np.linspace(0.0, sub_total, n_sub_segs + 1)
            c_s = np.concatenate([[0.0], np.cumsum(sub_lens)])
            cur_k = 0
            for s_val in t_s[1:]:
                while cur_k < len(sub_lens) - 1 and c_s[cur_k + 1] < s_val:
                    cur_k += 1
                ratio = (s_val - c_s[cur_k]) / sub_lens[cur_k] if sub_lens[cur_k] > 1e-9 else 0.0
                p = sub[cur_k] + np.clip(ratio, 0.0, 1.0) * (sub[cur_k + 1] - sub[cur_k])
                if np.linalg.norm(resampled[-1][:2] - p[:2]) > 0.3:
                    resampled.append(p)

    if is_closed:
        resampled[-1] = resampled[0]
    return np.asarray(resampled, dtype=float)


def shift_to_nearest_start(segment, ref_point):
    """
    단순 점 검색이 아닌, 선분(Edge) 위에 수직 투영하여 가장 가까운 정확한 위치를 찾아
    새로운 시작점을 삽입하고 배열을 재배치합니다.
    """
    pts = np.asarray(segment, dtype=float)
    if len(pts) < 2:
        return pts, pts[0]
        
    ref = np.array(ref_point[:2], dtype=float)
    min_dist = float('inf')
    best_pt = None
    best_idx = 0
    
    # 모든 선분에 대해 가장 가까운 투영점 찾기
    for i in range(len(pts) - 1):
        p1 = pts[i]
        p2 = pts[i+1]
        
        v = p2[:2] - p1[:2]
        w = ref - p1[:2]
        
        c1 = float(np.dot(w, v))
        c2 = float(np.dot(v, v))
        
        if c1 <= 0:
            closest = p1.copy()
        elif c2 <= c1:
            closest = p2.copy()
        else:
            b = c1 / c2
            closest = p1 + b * (p2 - p1)
            
        d = float(np.linalg.norm(ref - closest[:2]))
        if d < min_dist:
            min_dist = d
            best_pt = closest
            best_idx = i
            
    # 찾은 정확한 좌표를 삽입하고 배열을 재배치
    if np.linalg.norm(best_pt - pts[best_idx]) < 1e-6:
        shift_idx = best_idx
        out = np.concatenate([pts[shift_idx:-1], pts[:shift_idx+1]], axis=0)
    elif np.linalg.norm(best_pt - pts[best_idx+1]) < 1e-6:
        shift_idx = best_idx + 1
        out = np.concatenate([pts[shift_idx:-1], pts[:shift_idx+1]], axis=0)
    else:
        out_pts = [best_pt.copy()]
        for j in range(best_idx + 1, len(pts) - 1):
            out_pts.append(pts[j].copy())
        for j in range(0, best_idx + 1):
            out_pts.append(pts[j].copy())
        out_pts.append(best_pt.copy())
        out = np.asarray(out_pts, dtype=float)
        
    return out, best_pt

def _poly_arclen_s_xy(poly: np.ndarray) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if len(pts) < 2:
        return np.array([0.0], dtype=float)
    d = pts[1:] - pts[:-1]
    lens = np.linalg.norm(d[:, :2], axis=1)
    return np.concatenate([[0.0], np.cumsum(lens)])

def _resample_polyline_by_s(poly: np.ndarray, s_targets: np.ndarray) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if len(pts) < 2:
        return pts.copy()

    s = _poly_arclen_s_xy(pts)
    total = float(s[-1])
    if total < 1e-9:
        return pts[[0]].copy()

    seg = pts[1:] - pts[:-1]
    lens = np.linalg.norm(seg[:, :2], axis=1)

    s_targets = np.clip(np.asarray(s_targets, dtype=float), 0.0, total)

    out = []
    j = 0
    for st_val in s_targets:
        while j < len(lens) - 1 and s[j+1] < st_val:
            j += 1
        d = float(lens[j])
        if d < 1e-12:
            out.append(pts[j].copy())
        else:
            t = (st_val - s[j]) / d
            out.append((1.0 - t) * pts[j] + t * pts[j+1])
    return np.asarray(out, dtype=float)

def _insert_corner_neighbors(poly: np.ndarray, d_mm: float = 5.0,
                             collinear_eps: float = 1e-12,
                             min_sep_eps: float = 1e-6) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    n = len(pts)
    if n < 3 or d_mm <= 0:
        return pts.copy()

    out = [pts[0].copy()]

    for i in range(1, n - 1):
        p0 = pts[i - 1]
        p1 = pts[i]
        p2 = pts[i + 1]

        v1 = p1 - p0
        v2 = p2 - p1
        L1 = float(np.linalg.norm(v1[:2]))
        L2 = float(np.linalg.norm(v2[:2]))

        cross = v1[0]*v2[1] - v1[1]*v2[0]
        is_corner = abs(cross) > collinear_eps and L1 > 1e-9 and L2 > 1e-9

        if not is_corner:
            out.append(p1.copy())
            continue

        # before point
        if L1 > d_mm + min_sep_eps:
            u1 = v1 / L1
            p_before = p1 - u1 * d_mm
            if np.linalg.norm((p_before - out[-1])[:2]) > min_sep_eps:
                out.append(p_before)

        # corner itself
        if np.linalg.norm((p1 - out[-1])[:2]) > min_sep_eps:
            out.append(p1.copy())

        # after point
        if L2 > d_mm + min_sep_eps:
            u2 = v2 / L2
            p_after = p1 + u2 * d_mm
            if np.linalg.norm((p_after - out[-1])[:2]) > min_sep_eps:
                out.append(p_after)

    if np.linalg.norm((pts[-1] - out[-1])[:2]) > min_sep_eps:
        out.append(pts[-1].copy())

    return np.asarray(out, dtype=float)

def _resample_closed_polyline_xy(poly: np.ndarray, spacing: float) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if len(pts) < 2:
        return pts.copy()
    if np.linalg.norm(pts[0, :2] - pts[-1, :2]) > 1e-9:
        pts = np.vstack([pts, pts[0]])
    s = _poly_arclen_s_xy(pts)
    total = float(s[-1])
    if total < 1e-9:
        return pts.copy()
    step = max(float(spacing), 1.0)
    count = max(8, int(np.ceil(total / step)))
    targets = np.linspace(0.0, total, count + 1)
    out = _resample_polyline_by_s(pts, targets)
    if np.linalg.norm(out[0, :2] - out[-1, :2]) > 1e-9:
        out = np.vstack([out, out[0]])
    return out


def _resample_linestring_min_spacing(coords_xy: np.ndarray, spacing: float) -> np.ndarray:
    coords_xy = np.asarray(coords_xy, dtype=float)
    if coords_xy.ndim != 2 or coords_xy.shape[0] < 2:
        return coords_xy
    spacing = max(float(spacing), 1e-6)
    try:
        line = LineString(coords_xy)
    except Exception:
        return coords_xy
    total = float(line.length)
    if not np.isfinite(total) or total <= 1e-9:
        return coords_xy
    dists = [0.0]
    cur = spacing
    while cur < total - 1e-9:
        dists.append(cur)
        cur += spacing
    if total > dists[-1] + 1e-9:
        dists.append(total)
    pts = []
    for d in dists:
        pt = line.interpolate(d)
        pts.append([pt.x, pt.y])
    out = np.asarray(pts, dtype=float)
    if out.shape[0] >= 2 and np.linalg.norm(out[-1] - out[0]) < 1e-9:
        out = out[:-1]
    return out

def _compress_collinear_open_path(poly: np.ndarray, collinear_eps: float = 1e-6) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if pts.ndim != 2 or len(pts) <= 2:
        return pts
    out = [pts[0].copy()]
    for i in range(1, len(pts) - 1):
        p_prev = out[-1]
        p_curr = pts[i]
        p_next = pts[i + 1]
        v1 = p_curr[:2] - p_prev[:2]
        v2 = p_next[:2] - p_curr[:2]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 <= 1e-9 or n2 <= 1e-9:
            continue
        cross = abs(v1[0] * v2[1] - v1[1] * v2[0]) / (n1 * n2)
        if cross > collinear_eps:
            out.append(p_curr.copy())
    out.append(pts[-1].copy())
    return np.asarray(out, dtype=float)

def _compress_closed_ring_straights(poly: np.ndarray, collinear_eps: float = 1e-6) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if pts.ndim != 2 or len(pts) < 4:
        return pts
    ring = ensure_open_ring(pts)
    if len(ring) < 3:
        return pts
        
    keep = []
    n = len(ring)
    
    # 직선 구간에서 점이 삭제되어 간격이 너무 멀어지는 것을 방지하는 허용 거리 (mm)
    # 이 값을 15.0 정도로 두면 로봇의 가감속 충격(덜컹거림)이 완벽히 사라집니다.
    max_straight_dist = 15.0 
    
    for i in range(n):
        p_prev = ring[(i - 1) % n]
        p_curr = ring[i]
        p_next = ring[(i + 1) % n]
        
        v1 = p_curr[:2] - p_prev[:2]
        v2 = p_next[:2] - p_curr[:2]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        
        if n1 <= 1e-9 or n2 <= 1e-9:
            continue
            
        cross = abs(v1[0] * v2[1] - v1[1] * v2[0]) / (n1 * n2)
        
        # --- 수정된 판단 로직 ---
        should_keep = False
        
        # 1. 각도가 꺾이는 코너나 원형 곡선 구간이면 보존
        if cross > collinear_eps:
            should_keep = True
        # 2. 첫 번째 포인트는 무조건 보존
        elif len(keep) == 0:
            should_keep = True
        # 3. 일직선이더라도 마지막으로 저장한 포인트와의 거리가 15mm 이상 벌어지면 보존
        else:
            dist_from_last = float(np.linalg.norm(p_curr[:2] - keep[-1][:2]))
            if dist_from_last >= max_straight_dist:
                should_keep = True
                
        if should_keep:
            keep.append(p_curr.copy())
        # ------------------------
            
    if len(keep) < 3:
        keep = [ring[0].copy(), ring[len(ring)//2].copy(), ring[-1].copy()]
        
    out = np.asarray(keep, dtype=float)
    out = np.vstack([out, out[0]])
    return out
def _apply_fillet_to_path(seg3d_closed: np.ndarray, r_mm: float = 20.0, spacing_mm: float = 5.0) -> np.ndarray:
    seg3d_closed = np.asarray(seg3d_closed, dtype=float)
    if seg3d_closed.ndim != 2 or seg3d_closed.shape[0] < 4:
        return seg3d_closed
    if seg3d_closed.shape[1] < 3:
        seg3d_closed = np.c_[seg3d_closed[:, :2], np.zeros(len(seg3d_closed))]
    xy = seg3d_closed[:, :2]
    z_val = float(seg3d_closed[0, 2])
    if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[0]])
    poly = Polygon(xy)
    if poly.is_empty or not poly.is_valid or poly.area <= 1e-9:
        return seg3d_closed
    try:
        # 안쪽 모서리 라운딩(Positive -> Negative) 후 바깥쪽 모서리 라운딩(Negative -> Positive)
        rounded = poly.buffer(r_mm, join_style=1).buffer(-r_mm, join_style=1).buffer(-r_mm, join_style=1).buffer(r_mm, join_style=1)
    except Exception:
        return seg3d_closed
    if rounded.is_empty:
        return seg3d_closed
    if isinstance(rounded, MultiPolygon):
        rounded = max(rounded.geoms, key=lambda g: g.area if not g.is_empty else -1.0)
    if rounded.is_empty or rounded.area <= 1e-9:
        return seg3d_closed
    coords = np.asarray(rounded.exterior.coords, dtype=float)
    if len(coords) < 4:
        return seg3d_closed
    dense = _resample_linestring_min_spacing(coords, spacing=float(spacing_mm))
    if len(dense) < 3:
        dense = coords[:-1]
    out = np.column_stack([dense[:, 0], dense[:, 1], np.full(len(dense), z_val, dtype=float)])
    if np.linalg.norm(out[0, :2] - out[-1, :2]) > 1e-9:
        out = np.vstack([out, out[0]])
    return out




def _offset_inward_closed_path(seg3d_closed: np.ndarray, offset_dist: float) -> Tuple[np.ndarray, bool]:
    """
    폐곡선을 안쪽으로 offset_dist(노즐 반지름 등)만큼 오프셋합니다.
    오프셋 결과가 소멸되거나 형상이 역전(무효화)된 경우, (seg3d_closed, True)를 반환합니다.
    성공 시 (오프셋_경로, False)를 반환합니다.
    """
    seg3d_closed = np.asarray(seg3d_closed, dtype=float)
    if seg3d_closed.ndim != 2 or seg3d_closed.shape[0] < 3:
        return seg3d_closed, True
    if seg3d_closed.shape[1] < 3:
        seg3d_closed = np.c_[seg3d_closed[:, :2], np.zeros(len(seg3d_closed))]

    xy = seg3d_closed[:, :2]
    z_val = float(seg3d_closed[0, 2]) if len(seg3d_closed) > 0 else 0.0

    if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[0]])

    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
    except Exception:
        return seg3d_closed, True

    if poly.is_empty or poly.area <= 1e-9:
        return seg3d_closed, True

    d = float(offset_dist)
    if d <= 1e-9:
        return seg3d_closed, False

    try:
        # 다각형 안쪽 오프셋 (음수 버퍼)
        offset_poly = poly.buffer(-d)
    except Exception:
        return seg3d_closed, True

    if offset_poly.is_empty or offset_poly.area <= 1e-9:
        return seg3d_closed, True

    if isinstance(offset_poly, MultiPolygon):
        valid_geoms = [g for g in offset_poly.geoms if not g.is_empty and g.area > 1e-9]
        if not valid_geoms:
            return seg3d_closed, True
        offset_poly = max(valid_geoms, key=lambda g: g.area)

    coords = np.asarray(offset_poly.exterior.coords, dtype=float)
    if len(coords) < 3:
        return seg3d_closed, True

    out = np.column_stack([coords[:, 0], coords[:, 1], np.full(len(coords), z_val, dtype=float)])
    if np.linalg.norm(out[0, :2] - out[-1, :2]) > 1e-9:
        out = np.vstack([out, out[0]])
    return out, False




def _trace_boundary_full_loop(
    ring,
    p_start: np.ndarray,
    step_mm: float = 10.0,
    trim_end_mm: float = 0.0,
) -> List[np.ndarray]:
    """원본 꼭짓점(사각형 90도 모서리 등)을 100% 유지하면서 외곽선을 한 바퀴 돌고, 시작점 전 trim_end_mm만큼 덜 돌고 멈춤."""
    from shapely.geometry import Point
    from shapely.ops import substring
    L = float(ring.length)
    if L <= 1e-6:
        return [np.asarray(p_start, dtype=float)]
    d0 = float(ring.project(Point(float(p_start[0]), float(p_start[1]))))
    loop_len = max(L - max(float(trim_end_mm), 0.0), 0.0)
    if loop_len <= 1e-3:
        return [np.asarray(p_start, dtype=float)]

    d_end = d0 + loop_len
    coords = []
    if d_end <= L:
        seg = substring(ring, d0, d_end)
        coords.extend(list(seg.coords))
    else:
        seg1 = substring(ring, d0, L)
        seg2 = substring(ring, 0.0, d_end - L)
        coords.extend(list(seg1.coords))
        c2 = list(seg2.coords)
        if c2:
            coords.extend(c2[1:] if len(coords) > 0 and np.linalg.norm(np.asarray(coords[-1][:2]) - np.asarray(c2[0][:2])) < 1e-6 else c2)
    return [np.array([float(c[0]), float(c[1])], dtype=float) for c in coords]


def _build_alternating_xy_infill_path(
    seg3d_closed: np.ndarray,
    step_mm: float = 30.0,
    layer_idx: int = 0,
    line_count: int = 0,
) -> np.ndarray:
    """순수 X/Y 교차 지그재그(동일 층 내 교차선/복귀선 없음):
    짝수층은 좌하->우상 X축 왕복, 홀수층은 우상->좌하 Y축 왕복으로 모든 인접선 간격을 노즐 직경(step_mm) 이상 유지."""
    pts = np.asarray(seg3d_closed, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return pts
    z_val = float(pts[0, 2]) if pts.shape[1] >= 3 else 0.0
    xy = pts[:, :2]
    if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[0]])
    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
    except Exception:
        return pts
    if poly.is_empty or poly.area <= 1e-6:
        return pts
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)

    step = max(float(step_mm), 1.0)
    xmin, ymin, xmax, ymax = poly.bounds
    eps = step * 0.5

    def _extract_segs(geom):
        segs = []
        if geom.is_empty:
            return segs
        gtype = geom.geom_type
        if gtype == "LineString":
            c = np.asarray(geom.coords, dtype=float)
            if len(c) >= 2:
                segs.append((c[0], c[-1]))
        elif gtype in ("MultiLineString", "GeometryCollection"):
            for g in geom.geoms:
                segs.extend(_extract_segs(g))
        return segs

    zz_pts = []
    if layer_idx % 2 == 0:
        # 짝수층: 좌하 -> 우상 X축 왕복 (홀수 줄 수로 우상단 종료)
        y_lo, y_hi = ymin + eps, ymax - eps
        if y_hi <= y_lo:
            ys = [0.5 * (ymin + ymax)]
        else:
            if int(line_count) >= 2:
                n_lines = int(line_count)
            else:
                n_lines = max(3, int(round((y_hi - y_lo) / step)) + 1)
                if n_lines % 2 == 0:
                    n_lines += 1
            ys = np.linspace(y_lo, y_hi, n_lines)
        for idx, y in enumerate(ys):
            line = LineString([(xmin - 10.0, y), (xmax + 10.0, y)])
            segs = _extract_segs(poly.intersection(line))
            if not segs:
                continue
            reverse = (idx % 2 == 1)
            segs.sort(key=lambda s: min(s[0][0], s[1][0]), reverse=reverse)
            for p0, p1 in segs:
                if (p0[0] > p1[0]) != reverse:
                    p0, p1 = p1, p0
                zz_pts.append(p0)
                zz_pts.append(p1)
    else:
        # 홀수층: 우상 -> 좌하 Y축 왕복 (홀수 줄 수로 좌하단 종료)
        x_lo, x_hi = xmin + eps, xmax - eps
        if x_hi <= x_lo:
            xs = [0.5 * (xmin + xmax)]
        else:
            if int(line_count) >= 2:
                n_lines = int(line_count)
            else:
                n_lines = max(3, int(round((x_hi - x_lo) / step)) + 1)
                if n_lines % 2 == 0:
                    n_lines += 1
            xs = np.linspace(x_hi, x_lo, n_lines)
        for idx, x in enumerate(xs):
            line = LineString([(x, ymin - 10.0), (x, ymax + 10.0)])
            segs = _extract_segs(poly.intersection(line))
            if not segs:
                continue
            reverse = (idx % 2 == 0)
            segs.sort(key=lambda s: min(s[0][1], s[1][1]), reverse=reverse)
            for p0, p1 in segs:
                if (p0[1] > p1[1]) != reverse:
                    p0, p1 = p1, p0
                zz_pts.append(p0)
                zz_pts.append(p1)

    if len(zz_pts) < 2:
        return pts

    arr_xy = np.asarray(zz_pts, dtype=float)
    return np.column_stack([arr_xy[:, 0], arr_xy[:, 1], np.full(len(arr_xy), z_val, dtype=float)])


def _build_continuous_infill_path(
    seg3d_closed: np.ndarray,
    step_mm: float = 30.0,
    direction: str = "X",
    line_count: int = 0,
    layer_idx: int = 0,
) -> np.ndarray:
    """짝수층: 외곽선(시작점 전 노즐직경 트리밍) -> 내부 지그재그.
    홀수층: 직전층 내부 끝점에서 수직 상승 -> 내부 지그재그(역순) -> 외곽선."""
    pts = np.asarray(seg3d_closed, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return pts
    z_val = float(pts[0, 2]) if pts.shape[1] >= 3 else 0.0
    xy = pts[:, :2]
    if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[0]])
    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
    except Exception:
        return pts
    if poly.is_empty or poly.area <= 1e-6:
        return pts
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)

    step = max(float(step_mm), 1.0)
    xmin, ymin, xmax, ymax = poly.bounds
    eps = min(0.5, step * 0.05)

    def _extract_segs(geom):
        segs = []
        if geom.is_empty:
            return segs
        gtype = geom.geom_type
        if gtype == "LineString":
            c = np.asarray(geom.coords, dtype=float)
            if len(c) >= 2:
                segs.append((c[0], c[-1]))
        elif gtype in ("MultiLineString", "GeometryCollection"):
            for g in geom.geoms:
                segs.extend(_extract_segs(g))
        return segs

    try:
        zz_poly = poly.buffer(-step, join_style=2)
        if zz_poly.is_empty or zz_poly.area <= 1e-6:
            zz_poly = poly
    except Exception:
        zz_poly = poly

    zz_xmin, zz_ymin, zz_xmax, zz_ymax = zz_poly.bounds
    zz_pts = []
    if direction == "Y":
        x_lo, x_hi = zz_xmin + eps, zz_xmax - eps
        if x_hi <= x_lo:
            xs = [0.5 * (zz_xmin + zz_xmax)]
        else:
            if int(line_count) >= 2:
                n_lines = int(line_count)
            else:
                n_lines = max(2, int(round((x_hi - x_lo) / step)) + 1)
            xs = np.linspace(x_hi, x_lo, n_lines)
        for idx, x in enumerate(xs):
            line = LineString([(x, ymin - 10.0), (x, ymax + 10.0)])
            segs = _extract_segs(zz_poly.intersection(line))
            if not segs:
                continue
            reverse = (idx % 2 == 1)
            segs.sort(key=lambda s: min(s[0][1], s[1][1]), reverse=reverse)
            for p0, p1 in segs:
                if (p0[1] > p1[1]) != reverse:
                    p0, p1 = p1, p0
                zz_pts.append(p0)
                zz_pts.append(p1)
    else:
        y_lo, y_hi = zz_ymin + eps, zz_ymax - eps
        if y_hi <= y_lo:
            ys = [0.5 * (zz_ymin + zz_ymax)]
        else:
            if int(line_count) >= 2:
                n_lines = int(line_count)
            else:
                n_lines = max(2, int(round((y_hi - y_lo) / step)) + 1)
            ys = np.linspace(y_hi, y_lo, n_lines)
        for idx, y in enumerate(ys):
            line = LineString([(xmin - 10.0, y), (xmax + 10.0, y)])
            segs = _extract_segs(zz_poly.intersection(line))
            if not segs:
                continue
            reverse = (idx % 2 == 1)
            segs.sort(key=lambda s: min(s[0][0], s[1][0]), reverse=reverse)
            for p0, p1 in segs:
                if (p0[0] > p1[0]) != reverse:
                    p0, p1 = p1, p0
                zz_pts.append(p0)
                zz_pts.append(p1)

    if len(zz_pts) < 2:
        return pts

    from shapely.geometry import Point
    ring = poly.exterior
    p_entry_ext = ring.interpolate(ring.project(Point(float(zz_pts[0][0]), float(zz_pts[0][1]))))
    entry_pt = np.array([p_entry_ext.x, p_entry_ext.y], dtype=float)
    outer_loop = _trace_boundary_full_loop(ring, entry_pt, step_mm=step, trim_end_mm=step)

    if layer_idx % 2 == 0:
        path_xy = outer_loop + zz_pts
    else:
        path_xy = list(reversed(zz_pts)) + list(reversed(outer_loop))

    arr_xy = np.asarray(path_xy, dtype=float)
    out = np.column_stack([arr_xy[:, 0], arr_xy[:, 1], np.full(len(arr_xy), z_val, dtype=float)])
    return out

def trim_open_line_tail(segment: np.ndarray, trim_distance: float) -> np.ndarray:
    pts = np.asarray(segment, dtype=float)
    if len(pts) < 2 or trim_distance <= 0:
        return pts

    n = len(pts)
    lens = []
    for i in range(n - 1):
        lens.append(float(np.linalg.norm((pts[i+1] - pts[i])[:2])))

    total = sum(lens)
    if total <= trim_distance:
        return pts[:1]

    target = total - trim_distance
    acc = 0.0
    out = [pts[0].copy()]

    for i in range(n - 1):
        if acc + lens[i] < target:
            acc += lens[i]
            out.append(pts[i+1].copy())
        else:
            p = pts[i]
            q = pts[i+1]
            d = lens[i]
            cut = p + ((target - acc) / d) * (q - p) if d > 0 else p.copy()
            out.append(cut)
            break

    return np.asarray(out, dtype=float)

def _extract_centerline_if_thin(seg3d_closed: np.ndarray, max_thickness_mm: float = 0.1, ref_pt: np.ndarray = None):
    seg3d_closed = np.asarray(seg3d_closed, dtype=float)
    if seg3d_closed.shape[0] < 4:
        return seg3d_closed, False

    xy = seg3d_closed[:, :2]
    z_val = float(np.mean(seg3d_closed[:, 2])) if seg3d_closed.shape[1] >= 3 else 0.0

    if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
        xy = np.vstack([xy, xy[0]])

    try:
        from shapely.geometry import Polygon
        poly = Polygon(xy)
    except Exception:
        return seg3d_closed, False

    if poly.is_empty or (not poly.is_valid) or poly.area <= 1e-9:
        return seg3d_closed, False

    if len(poly.interiors) > 0:
        return seg3d_closed, False

    coords = list(poly.exterior.coords)
    if len(coords) < 5:
        return seg3d_closed, False
    coords = coords[:-1]

    perimeter = float(poly.exterior.length)
    area = float(poly.area)
    disc = perimeter * perimeter - 16.0 * area
    if disc <= 0.0:
        return seg3d_closed, False

    est_thickness = (perimeter - np.sqrt(disc)) / 4.0
    if (not np.isfinite(est_thickness)) or est_thickness <= 0.0:
        return seg3d_closed, False

    judge_tol = max(1.0, est_thickness * 0.05)
    if est_thickness > float(max_thickness_mm) + judge_tol:
        return seg3d_closed, False

    n = len(coords)
    edge_lengths = []
    for i in range(n):
        p1 = np.asarray(coords[i], dtype=float)
        p2 = np.asarray(coords[(i + 1) % n], dtype=float)
        edge_lengths.append(float(np.linalg.norm(p2 - p1)))

    end_tol = max(2.0, est_thickness * 0.12)
    candidates = [i for i, d in enumerate(edge_lengths) if abs(d - est_thickness) <= end_tol]
    if len(candidates) < 2:
        return seg3d_closed, False

    best_pair = None
    best_sep = -1
    best_score = None
    for a_i in range(len(candidates) - 1):
        for b_i in range(a_i + 1, len(candidates)):
            a = candidates[a_i]
            b = candidates[b_i]
            sep = min((b - a) % n, (a - b) % n)
            score = abs(edge_lengths[a] - est_thickness) + abs(edge_lengths[b] - est_thickness)
            if sep > best_sep or (sep == best_sep and (best_score is None or score < best_score)):
                best_pair = (a, b)
                best_sep = sep
                best_score = score

    if best_pair is None:
        return seg3d_closed, False

    idx1, idx2 = best_pair
    if idx1 > idx2:
        idx1, idx2 = idx2, idx1

    path1 = coords[idx1 + 1 : idx2 + 1]
    path2 = coords[idx2 + 1 :] + coords[: idx1 + 1]
    if len(path1) < 2 or len(path2) < 2:
        return seg3d_closed, False

    path2 = path2[::-1]

    def _dedupe(points):
        pts = np.asarray(points, dtype=float)
        if len(pts) <= 1:
            return pts
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-9:
                keep.append(i)
        return pts[keep]

    def _resample(points, count):
        pts = _dedupe(points)
        if len(pts) == 0:
            return pts
        if len(pts) == 1:
            return np.repeat(pts[:1], count, axis=0)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = float(np.sum(seg))
        if total <= 1e-9:
            return np.repeat(pts[:1], count, axis=0)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        targets = np.linspace(0.0, total, count)
        out = []
        j = 0
        for t in targets:
            while j < len(seg) - 1 and cum[j + 1] < t:
                j += 1
            denom = seg[j] if seg[j] > 1e-12 else 1.0
            alpha = (t - cum[j]) / denom
            out.append(pts[j] * (1.0 - alpha) + pts[j + 1] * alpha)
        return np.asarray(out, dtype=float)

    sample_count = int(max(32, min(2000, max(len(path1), len(path2)))))
    p1 = _resample(path1, sample_count)
    p2 = _resample(path2, sample_count)
    if len(p1) < 2 or len(p2) < 2:
        return seg3d_closed, False

    same_dir = np.linalg.norm(p1[0] - p2[0]) + np.linalg.norm(p1[-1] - p2[-1])
    rev_dir = np.linalg.norm(p1[0] - p2[-1]) + np.linalg.norm(p1[-1] - p2[0])
    if rev_dir < same_dir:
        p2 = p2[::-1]

    center_pts = 0.5 * (p1 + p2)
    center_pts = _dedupe(center_pts)
    if len(center_pts) < 2:
        return seg3d_closed, False

    if ref_pt is not None:
        ref_xy = np.asarray(ref_pt, dtype=float)[:2]
        if np.linalg.norm(center_pts[0] - ref_xy) > np.linalg.norm(center_pts[-1] - ref_xy):
            center_pts = center_pts[::-1]

    seg3d_out = np.column_stack([center_pts[:, 0], center_pts[:, 1], np.full(len(center_pts), z_val)])
    return seg3d_out, True


def _make_seam_at_midpoint(segment: np.ndarray) -> np.ndarray:
    pts = np.asarray(segment, dtype=float)
    if len(pts) < 2:
        return pts
    if np.linalg.norm(pts[0, :2] - pts[-1, :2]) < 1e-9:
        pts = pts[:-1]

    n = len(pts)
    lens = np.linalg.norm(pts[1:, :2] - pts[:-1, :2], axis=1)
    lens = np.append(lens, np.linalg.norm(pts[0, :2] - pts[-1, :2]))
    max_idx = int(np.argmax(lens))

    p1 = pts[max_idx]
    p2 = pts[(max_idx + 1) % n]
    mid = (p1 + p2) / 2.0

    out = [mid]
    for i in range(1, n + 1):
        out.append(pts[(max_idx + i) % n].copy())
    out.append(mid.copy())
    return np.asarray(out, dtype=float)

def _shift_ring_start_along_path(segment: np.ndarray, shift_dist: float) -> np.ndarray:
    """폐곡선의 시작점을 둘레를 따라 shift_dist 만큼 이동시킵니다. (코너에서 시작하는 것을 방지)"""
    pts = np.asarray(segment, dtype=float)
    if len(pts) < 2 or shift_dist <= 0:
        return pts
    
    # 닫힌 루프 확인 및 중복 끝점 제거
    if np.linalg.norm(pts[0, :2] - pts[-1, :2]) < 1e-9:
        pts = pts[:-1]
        
    n = len(pts)
    lens = np.linalg.norm(pts[1:, :2] - pts[:-1, :2], axis=1)
    lens = np.append(lens, np.linalg.norm(pts[0, :2] - pts[-1, :2]))
    total = float(np.sum(lens))
    
    shift_dist = shift_dist % total
    if shift_dist < 1e-5:
        return np.vstack([pts, pts[0]]) # 닫아서 반환
        
    acc = 0.0
    i = 0
    while i < n and acc + lens[i] < shift_dist:
        acc += lens[i]
        i += 1
        
    p = pts[i]
    q = pts[(i + 1) % n]
    d = lens[i]
    
    cut = p + ((shift_dist - acc) / d) * (q - p) if d > 0 else p.copy()
    
    out = [cut]
    for j in range(1, n + 1):
        idx = (i + j) % n
        out.append(pts[idx].copy())
        
    out.append(cut.copy())
    return np.asarray(out, dtype=float)

# =========================
# Plotly: STL (정적)
# =========================
def _apply_translation_to_mesh(mesh: trimesh.Trimesh, dx: float, dy: float, dz: float = 0.0) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_translation([float(dx), float(dy), float(dz)])
    return m


def _apply_rotation_about_centroid(mesh: trimesh.Trimesh, rz_deg: float = 0.0, rx_deg: float = 0.0, ry_deg: float = 0.0) -> trimesh.Trimesh:
    m = mesh.copy()
    c = np.asarray(m.bounding_box.centroid, dtype=float)
    T1 = trimesh.transformations.translation_matrix(-c)
    T2 = trimesh.transformations.translation_matrix(c)
    Rz = trimesh.transformations.rotation_matrix(np.deg2rad(float(rz_deg)), [0, 0, 1])
    Rx = trimesh.transformations.rotation_matrix(np.deg2rad(float(rx_deg)), [1, 0, 0])
    Ry = trimesh.transformations.rotation_matrix(np.deg2rad(float(ry_deg)), [0, 1, 0])
    M = T2 @ (Rz @ Rx @ Ry) @ T1
    m.apply_transform(M)
    return m


def plot_trimesh(mesh: trimesh.Trimesh, height=820) -> go.Figure:
    v = mesh.vertices
    f = mesh.faces
    fig = go.Figure(data=[go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2],
        i=f[:, 0], j=f[:, 1], k=f[:, 2],
        color="#888888", opacity=0.6, flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.9, roughness=0.9, specular=0.1)
    )])
    fig.update_layout(
        scene=dict(aspectmode="data", camera=dict(projection=dict(type="orthographic"))),
        height=height, margin=dict(l=0, r=0, t=10, b=0)
    )
    return fig

def make_slice_z_values(mesh, z_int: float) -> List[float]:
    zmin = float(mesh.bounds[0, 2])
    zmax = float(mesh.bounds[1, 2])
    height = zmax - zmin
    if not np.isfinite(zmin) or not np.isfinite(zmax) or height <= 1e-9:
        return []
    zstep = max(float(z_int), 1e-9)
    first_z = zmin + 0.5 * zstep
    if first_z >= zmax - 1e-9:
        return [float(zmin + 0.5 * height)]
    zvalues = []
    z = first_z
    while z < zmax - 1e-9:
        zvalues.append(float(z))
        z += zstep
    return zvalues


# =========================
# 바닥면 STL 추종 (전체 추종: 셀 경계 패딩 + Z 클램핑 + 단일점 스파이크 제거 + 법선 기반 Rx/Ry)
# =========================
def load_floor_mesh_from_bytes(raw_bytes: bytes) -> trimesh.Trimesh:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    loaded = trimesh.load(tmp_path)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError("바닥면 STL에 유효한 메시가 없습니다.")
        mesh_f = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh_f = loaded.copy()
    else:
        raise ValueError("바닥면 STL을 Trimesh로 불러올 수 없습니다.")
    extents = np.asarray(mesh_f.extents, dtype=float)
    max_extent = float(np.max(extents)) if extents.size else 0.0
    if 0.0 < max_extent <= 20.0:
        mesh_f.apply_scale(1000.0)
    return mesh_f


def query_floor_surface(floor_mesh: trimesh.Trimesh, xy_points: np.ndarray, default_z: float = 0.0):
    xy = np.asarray(xy_points, dtype=float)
    n = len(xy)
    z_out = np.full(n, float(default_z), dtype=float)
    normals_out = np.zeros((n, 3), dtype=float)
    normals_out[:, 2] = 1.0
    if floor_mesh is None or n == 0 or len(floor_mesh.faces) == 0:
        return z_out, normals_out, 0

    vertices = np.asarray(floor_mesh.vertices, dtype=float)
    faces = np.asarray(floor_mesh.faces, dtype=np.int32)
    face_normals = np.asarray(floor_mesh.face_normals, dtype=float)

    tris = vertices[faces]
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]

    d00 = v1[:, 0] - v0[:, 0]
    d01 = v1[:, 1] - v0[:, 1]
    d10 = v2[:, 0] - v0[:, 0]
    d11 = v2[:, 1] - v0[:, 1]
    det = d00 * d11 - d01 * d10
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return z_out, normals_out, 0

    v0 = v0[valid]; v1 = v1[valid]; v2 = v2[valid]
    d00 = d00[valid]; d01 = d01[valid]; d10 = d10[valid]; d11 = d11[valid]
    inv_det = 1.0 / det[valid]
    fn = face_normals[valid].copy()
    fn[fn[:, 2] < 0.0] *= -1.0
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn /= np.where(fn_norm < 1e-12, 1.0, fn_norm)

    tri_zmin = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    tri_zmax = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    tmin_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tmax_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tmin_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tmax_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    gx0, gx1 = float(tmin_x.min()), float(tmax_x.max())
    gy0, gy1 = float(tmin_y.min()), float(tmax_y.max())
    span_x = max(gx1 - gx0, 1e-6)
    span_y = max(gy1 - gy0, 1e-6)
    G = 64
    cell_x = span_x / G
    cell_y = span_y / G

    # ±1 셀 패딩으로 셀 경계 삼각형 누락 원천 차단
    ix0 = np.clip(((tmin_x - gx0) / cell_x).astype(int) - 1, 0, G - 1)
    ix1 = np.clip(((tmax_x - gx0) / cell_x).astype(int) + 1, 0, G - 1)
    iy0 = np.clip(((tmin_y - gy0) / cell_y).astype(int) - 1, 0, G - 1)
    iy1 = np.clip(((tmax_y - gy0) / cell_y).astype(int) + 1, 0, G - 1)

    grid = {}
    for ti in range(len(v0)):
        for cx in range(ix0[ti], ix1[ti] + 1):
            for cy in range(iy0[ti], iy1[ti] + 1):
                key = (cx, cy)
                if key not in grid:
                    grid[key] = [ti]
                else:
                    grid[key].append(ti)
    for k in grid:
        grid[k] = np.asarray(grid[k], dtype=np.int32)

    in_bounds = (
        (xy[:, 0] >= gx0 - 1e-4) & (xy[:, 0] <= gx1 + 1e-4) &
        (xy[:, 1] >= gy0 - 1e-4) & (xy[:, 1] <= gy1 + 1e-4)
    )
    q_idx_all = np.nonzero(in_bounds)[0]
    if len(q_idx_all) == 0:
        return z_out, normals_out, 0

    q_cx = np.clip(((xy[q_idx_all, 0] - gx0) / cell_x).astype(int), 0, G - 1)
    q_cy = np.clip(((xy[q_idx_all, 1] - gy0) / cell_y).astype(int), 0, G - 1)
    cell_ids = q_cx * G + q_cy
    order = np.argsort(cell_ids)
    q_idx_sorted = q_idx_all[order]
    cell_sorted = cell_ids[order]
    uniq_cells, starts = np.unique(cell_sorted, return_index=True)
    ends = np.append(starts[1:], len(cell_sorted))

    best_z = np.full(n, -np.inf, dtype=float)
    best_tri = np.full(n, -1, dtype=np.int32)
    eps = 1e-5

    for cid, s, e in zip(uniq_cells, starts, ends):
        cx, cy = divmod(int(cid), G)
        t_ids = grid.get((cx, cy))
        if t_ids is None:
            continue
        q_ids = q_idx_sorted[s:e]
        px = xy[q_ids, 0][:, None]
        py = xy[q_ids, 1][:, None]

        rx = px - v0[t_ids, 0][None, :]
        ry = py - v0[t_ids, 1][None, :]
        u = (rx * d11[t_ids][None, :] - ry * d10[t_ids][None, :]) * inv_det[t_ids][None, :]
        v = (d00[t_ids][None, :] * ry - d01[t_ids][None, :] * rx) * inv_det[t_ids][None, :]
        hit = (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps)
        if not np.any(hit):
            continue
        # 외삽 오차 방지: u, v 클램핑 후 삼각형 [zmin, zmax] 범위로 제한
        u_c = np.clip(u, 0.0, 1.0)
        v_c = np.clip(v, 0.0, 1.0)
        s_uv = u_c + v_c
        over_uv = s_uv > 1.0
        u_c = np.where(over_uv, u_c / np.where(over_uv, s_uv, 1.0), u_c)
        v_c = np.where(over_uv, v_c / np.where(over_uv, s_uv, 1.0), v_c)

        z_vals = (
            v0[t_ids, 2][None, :]
            + u_c * (v1[t_ids, 2] - v0[t_ids, 2])[None, :]
            + v_c * (v2[t_ids, 2] - v0[t_ids, 2])[None, :]
        )
        z_vals = np.clip(z_vals, tri_zmin[t_ids][None, :], tri_zmax[t_ids][None, :])
        z_vals = np.where(hit, z_vals, -np.inf)
        max_pos = np.argmax(z_vals, axis=1)
        max_z = z_vals[np.arange(len(q_ids)), max_pos]
        upd = max_z > best_z[q_ids]
        if np.any(upd):
            best_z[q_ids[upd]] = max_z[upd]
            best_tri[q_ids[upd]] = t_ids[max_pos[upd]]

    hit_mask = best_tri >= 0
    hit_count = int(np.sum(hit_mask))
    z_out[hit_mask] = best_z[hit_mask]
    normals_out[hit_mask] = fn[best_tri[hit_mask]]

    if 0 < hit_count < n:
        hit_idx = np.nonzero(hit_mask)[0]
        miss_idx = np.nonzero(~hit_mask)[0]
        z_out[miss_idx] = np.interp(miss_idx, hit_idx, z_out[hit_idx])
        for c_i in range(3):
            normals_out[miss_idx, c_i] = np.interp(miss_idx, hit_idx, normals_out[hit_idx, c_i])
        m_norms = np.linalg.norm(normals_out[miss_idx], axis=1, keepdims=True)
        normals_out[miss_idx] /= np.where(m_norms < 1e-12, 1.0, m_norms)

    return z_out, normals_out, hit_count


def _despike_z_1d(z_arr: np.ndarray, threshold_mm: float = 2.0) -> np.ndarray:
    """단일 포인트 V자 스파이크가 있으면 양옆 점 평균으로 보정합니다."""
    z = np.asarray(z_arr, dtype=float).copy()
    if len(z) < 3:
        return z
    for _ in range(2):
        mid = 0.5 * (z[:-2] + z[2:])
        diff = np.abs(z[1:-1] - mid)
        neighbor_diff = np.abs(z[2:] - z[:-2])
        spike = (diff > float(threshold_mm)) & (diff > 2.5 * np.maximum(neighbor_diff, 0.5))
        if not np.any(spike):
            break
        z[1:-1] = np.where(spike, mid, z[1:-1])
    return z


def _resample_poly_xy_for_floor(poly: np.ndarray, max_step_mm: float = 15.0) -> np.ndarray:
    pts = np.asarray(poly, dtype=float)
    if len(pts) < 2 or max_step_mm <= 0.0:
        return pts
    out = [pts[0].copy()]
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i + 1]
        d = float(np.linalg.norm(p2[:2] - p1[:2]))
        if d > max_step_mm:
            n_seg = int(np.ceil(d / max_step_mm))
            for k in range(1, n_seg + 1):
                alpha = k / n_seg
                out.append(p1 * (1.0 - alpha) + p2 * alpha)
        else:
            out.append(p2.copy())
    return np.asarray(out, dtype=float)


def align_floor_mesh_xy_to_items(floor_mesh: trimesh.Trimesh, items) -> trimesh.Trimesh:
    if floor_mesh is None or not items:
        return floor_mesh
    pts_list = [np.asarray(poly, dtype=float)[:, :2] for poly, _, _ in items if poly is not None and len(poly) > 0]
    if not pts_list:
        return floor_mesh
    all_xy = np.vstack(pts_list)
    path_center_xy = 0.5 * (all_xy.min(axis=0) + all_xy.max(axis=0))
    floor_center_xy = 0.5 * (floor_mesh.bounds[0, :2] + floor_mesh.bounds[1, :2])
    shift = path_center_xy - floor_center_xy
    m = floor_mesh.copy()
    m.apply_translation([float(shift[0]), float(shift[1]), 0.0])
    return m


def deform_items_by_floor(
    items: List[Tuple[np.ndarray, Optional[np.ndarray], bool]],
    floor_mesh: trimesh.Trimesh,
    z_offset_mm: float = 0.0,
    resample_step_mm: float = 15.0,
    conform_mode: str = "vertical",
    layer_height_mm: float = 15.0,
    return_meta: bool = False,
):
    meta = {
        "mode": conform_mode,
        "z_floor_ref": 0.0,
        "n_layers": 1,
        "layer_height_mm": float(layer_height_mm),
    }
    if not items or floor_mesh is None:
        return (items, 0, 0, meta) if return_meta else (items, 0, 0)

    prepared = []
    print_z_vals = []
    print_floor_z_vals = []
    total_hits = 0
    total_pts = 0

    for poly, evals, is_travel in items:
        if poly is None or len(poly) < 2:
            prepared.append((poly, evals, is_travel, None, None))
            continue
        p = np.asarray(poly, dtype=float).copy()
        if (not is_travel) and resample_step_mm > 0.0:
            p = _resample_poly_xy_for_floor(p, max_step_mm=float(resample_step_mm))
            if evals is not None:
                new_e = [0.0]
                tot = 0.0
                for a, b in zip(p[:-1], p[1:]):
                    tot += float(np.linalg.norm(b[:2] - a[:2])) * EXTRUSION_K
                    new_e.append(tot)
                evals = np.array(new_e, dtype=float)
        z_floor, normals, h_cnt = query_floor_surface(floor_mesh, p[:, :2], default_z=0.0)
        if not is_travel:
            z_floor = _despike_z_1d(z_floor, threshold_mm=2.0)
            print_z_vals.append(p[:, 2])
            print_floor_z_vals.append(z_floor)
        total_hits += h_cnt
        total_pts += len(p)
        prepared.append((p, evals, is_travel, z_floor, normals))

    z_min_orig = 0.0
    z_max_orig = 0.0
    z_span = 0.0
    z_floor_ref = 0.0
    n_layers = 1
    if print_z_vals:
        all_pz = np.concatenate(print_z_vals)
        uniq_z = np.unique(np.round(all_pz, 3))
        n_layers = max(1, int(len(uniq_z)))
        z_min_orig = float(uniq_z[0])
        z_max_orig = float(uniq_z[-1])
        z_span = max(z_max_orig - z_min_orig, 0.0)
    if print_floor_z_vals:
        z_floor_ref = float(np.mean(np.concatenate(print_floor_z_vals)))

    h0 = (z_span / float(n_layers - 1)) if (n_layers > 1 and z_span > 1e-6) else float(layer_height_mm)
    meta = {
        "mode": conform_mode,
        "z_floor_ref": z_floor_ref,
        "n_layers": n_layers,
        "layer_height_mm": h0,
    }

    deformed = []
    for p, evals, is_travel, z_floor, normals in prepared:
        if p is None or z_floor is None:
            deformed.append((p, evals, is_travel))
            continue
        p_out = p.copy()
        if conform_mode == "normal_fan":
            h_vals = p_out[:, 2] + float(z_offset_mm)
            p_out[:, 0] = p_out[:, 0] + h_vals * normals[:, 0]
            p_out[:, 1] = p_out[:, 1] + h_vals * normals[:, 1]
            p_out[:, 2] = z_floor + h_vals * normals[:, 2]
        elif conform_mode == "top_flatten":
            if z_span > 1e-6:
                t = np.clip((p_out[:, 2] - z_min_orig) / z_span, 0.0, 1.0)
            else:
                t = np.zeros(len(p_out), dtype=float)
            p_out[:, 2] = p_out[:, 2] + (1.0 - t) * z_floor + t * z_floor_ref + float(z_offset_mm)
        elif conform_mode == "bottom_flatten":
            if z_span > 1e-6:
                t = np.clip((p_out[:, 2] - z_min_orig) / z_span, 0.0, 1.0)
            else:
                t = np.zeros(len(p_out), dtype=float)
            p_out[:, 2] = p_out[:, 2] + t * (z_floor - z_floor_ref) + float(z_offset_mm)
        else:
            p_out[:, 2] = p_out[:, 2] + z_floor + float(z_offset_mm)
        deformed.append((p_out, evals, is_travel))

    if return_meta:
        return deformed, total_hits, total_pts, meta
    return deformed, total_hits, total_pts


def generate_gcode_from_deformed_items(
    items: List[Tuple[np.ndarray, Optional[np.ndarray], bool]],
    feed=2000,
    e_on: bool = False,
    start_e_on: bool = False,
    start_e_val: float = 0.1,
    m30_on: bool = False,
    use_custom_range: bool = False,
    custom_start_idx: int = 1,
    custom_end_idx: Optional[int] = None,
) -> str:
    g = ["; *** Generated by 3DCP Slicer (Floor Conformal) ***", "G21", "G90"]
    if e_on:
        g.append("M83")

    all_point_moves = []
    for poly, evals, is_travel in (items or []):
        if poly is None or len(poly) < 2 or is_travel:
            continue
        pts = np.asarray(poly, dtype=float)
        start = pts[0]
        all_point_moves.append({
            "is_start": True,
            "x": float(start[0]),
            "y": float(start[1]),
            "z": float(start[2]),
            "dist": 0.0,
        })
        for p1, p2 in zip(pts[:-1], pts[1:]):
            dist = float(np.linalg.norm(p2[:3] - p1[:3]))
            all_point_moves.append({
                "is_start": False,
                "x": float(p2[0]),
                "y": float(p2[1]),
                "z": float(p2[2]),
                "dist": dist,
            })

    total_pts = len(all_point_moves)
    if total_pts == 0:
        if m30_on:
            g.append("M30")
        return "\n".join(g)

    s_idx = max(1, int(custom_start_idx)) if use_custom_range else 1
    e_idx = min(total_pts, int(custom_end_idx)) if (use_custom_range and custom_end_idx is not None) else total_pts
    if s_idx > e_idx:
        s_idx, e_idx = e_idx, s_idx

    selected_moves = all_point_moves[s_idx - 1 : e_idx]
    for i, mv in enumerate(selected_moves):
        px, py, pz = mv["x"], mv["y"], mv["z"]
        if mv["is_start"] or i == 0:
            g.append(f"G01 F{feed}")
            if start_e_on:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f} E{start_e_val:.5f}")
            else:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f}")
        else:
            if e_on:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f} E{mv['dist'] * EXTRUSION_K:.5f}")
            else:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f}")

    g.append(f"G01 F{feed}")
    if m30_on:
        g.append("M30")
    return "\n".join(g)


def compute_layer_normals_from_nodes(
    nodes: list,
    jump_thresh_mm: float = 60.0,
    layer_height_mm: float = 15.0,
) -> np.ndarray:
    n = len(nodes)
    normals = np.zeros((n, 3), dtype=float)
    normals[:, 2] = 1.0
    if n < 2:
        return normals
    pts = np.array([
        [
            float(nd.get("raw_x", nd.get("x", 0.0))),
            float(nd.get("raw_y", nd.get("y", 0.0))),
            float(nd.get("raw_z", nd.get("z", 0.0))),
        ]
        for nd in nodes
    ], dtype=float)
    extr = np.array([bool(nd.get("extr", False)) for nd in nodes], dtype=bool)
    use_extr_mask = bool(np.any(extr))
    active = extr if use_extr_mask else np.ones(n, dtype=bool)
    z_jump_thresh = max(4.0, 0.35 * float(layer_height_mm))

    def _same_layer_step(a: np.ndarray, b: np.ndarray) -> bool:
        dxy = float(np.linalg.norm(b[:2] - a[:2]))
        dz = abs(float(b[2] - a[2]))
        if dxy > jump_thresh_mm:
            return False
        if dz > z_jump_thresh:
            return False
        if dxy > 1e-6 and (dz / dxy) > 1.0:
            return False
        return True

    for i in range(n):
        if not active[i]:
            continue
        has_prev = (i > 0) and active[i - 1] and _same_layer_step(pts[i - 1], pts[i])
        has_next = (i < n - 1) and active[i + 1] and _same_layer_step(pts[i], pts[i + 1])
        if has_prev and has_next:
            tvec = pts[i + 1] - pts[i - 1]
        elif has_next:
            tvec = pts[i + 1] - pts[i]
        elif has_prev:
            tvec = pts[i] - pts[i - 1]
        else:
            continue
        dx, dy, dz = float(tvec[0]), float(tvec[1]), float(tvec[2])
        l_xy = float(np.hypot(dx, dy))
        if l_xy < 1e-6 or abs(dz) < 1e-6:
            continue
        l_3d = float(np.hypot(l_xy, dz))
        normals[i, 0] = -(dx * dz) / (l_xy * l_3d)
        normals[i, 1] = -(dy * dz) / (l_xy * l_3d)
        normals[i, 2] = l_xy / l_3d
    return normals


def compute_nozzle_angles_from_normals(
    normals: np.ndarray,
    base_rx: float,
    base_ry: float,
    rz_deg: float = 0.0,
    tilt_gain: float = 1.0,
    max_tilt_deg: float = 15.0,
    invert_rx: bool = False,
    invert_ry: bool = False,
    smooth_window: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    nrm = np.asarray(normals, dtype=float)
    nx, ny, nz = nrm[:, 0], nrm[:, 1], np.maximum(nrm[:, 2], 1e-6)
    d_rx = np.rad2deg(np.arctan2(-ny, nz))
    d_ry = np.rad2deg(np.arctan2(nx, np.sqrt(ny * ny + nz * nz)))

    rz_rad = np.deg2rad(float(rz_deg))
    c, s = np.cos(rz_rad), np.sin(rz_rad)
    r_rx = c * d_rx + s * d_ry
    r_ry = -s * d_rx + c * d_ry

    if invert_rx:
        r_rx = -r_rx
    if invert_ry:
        r_ry = -r_ry

    r_rx = r_rx * float(tilt_gain)
    r_ry = r_ry * float(tilt_gain)

    if int(smooth_window) > 1 and len(r_rx) >= int(smooth_window):
        w = int(smooth_window)
        kernel = np.ones(w, dtype=float) / float(w)
        r_rx = np.convolve(np.pad(r_rx, (w // 2, w - 1 - w // 2), mode="edge"), kernel, mode="valid")
        r_ry = np.convolve(np.pad(r_ry, (w // 2, w - 1 - w // 2), mode="edge"), kernel, mode="valid")

    lim = abs(float(max_tilt_deg))
    r_rx = np.clip(r_rx, -lim, lim)
    r_ry = np.clip(r_ry, -lim, lim)

    return float(base_rx) + r_rx, float(base_ry) + r_ry


def generate_gcode(mesh, z_int=30.0, feed=2000, ref_pt_user=(0.0, 0.0),
                   e_on=False, start_e_on=False, start_e_val=0.1,
                   trim_dist=30.0, min_spacing=5.0, auto_start=False, m30_on=False,
                   seq_print=False, seq_group_inner=True, nozzle_width=0.0, enable_inward_offset=False,
                   skip_invalid_offset=True, thin_wall_centerline_threshold_mm=0.1,
                   use_custom_range=False, custom_start_idx=1, custom_end_idx=None):
    g = ["; *** Generated by 3DCP Slicer ***", "G21", "G90"]
    if e_on:
        g.append("M83")

    if seq_print:
        raw_sub_meshes = mesh.split(only_watertight=False)
        raw_sub_meshes = sorted(raw_sub_meshes, key=lambda m: m.bounds[0][0])

        if seq_group_inner:
            groups = []
            for m in raw_sub_meshes:
                b1 = m.bounds
                placed = False
                for g_dict in groups:
                    b2 = g_dict['bounds']
                    if not (b1[1][0] < b2[0][0] - 1.0 or b1[0][0] > b2[1][0] + 1.0 or
                            b1[1][1] < b2[0][1] - 1.0 or b1[0][1] > b2[1][1] + 1.0):
                        g_dict['mesh'] = g_dict['mesh'] + m
                        g_dict['bounds'][0] = np.minimum(g_dict['bounds'][0], b1[0])
                        g_dict['bounds'][1] = np.maximum(g_dict['bounds'][1], b1[1])
                        placed = True
                        break
                if not placed:
                    groups.append({'mesh': m, 'bounds': [b1[0].copy(), b1[1].copy()]})
            submeshes = [g_dict['mesh'] for g_dict in groups]
        else:
            submeshes = raw_sub_meshes
        g[0] = "; *** Generated by 3DCP Slicer (Sequential Printing) ***"
    else:
        submeshes = [mesh]

    safe_z_clearance = float(mesh.bounds[1][2]) + 150.0
    prev_start_xy = None
    all_point_moves = []

    for subidx, submesh in enumerate(submeshes):
        z_values = make_slice_z_values(submesh, z_int)

        for zidx, z in enumerate(z_values):
            print_z = z + 0.5 * float(z_int)
            sec = submesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            if sec is None: continue
            try:
                slice_2D, to_3D = sec.to_2D()
            except Exception: continue

            segments = []
            for seg in slice_2D.discrete:
                seg = np.array(seg)
                seg3d = (to_3D @ np.hstack([seg, np.zeros((len(seg), 1)), np.ones((len(seg), 1))]).T).T[:, :3]
                seg3d[:, 2] = print_z
                segments.append(seg3d)
            if not segments: continue

            segment_jobs = _merge_thin_wall_pairs_to_centerlines(segments, max_thickness_mm=float(thin_wall_centerline_threshold_mm))
            ref_pt_layer = prev_start_xy if (auto_start and prev_start_xy is not None) else np.array(ref_pt_user, dtype=float)
            current_ref_pt = ref_pt_layer.copy()

            for iseg, job in enumerate(segment_jobs):
                seg3d = np.asarray(job["seg3d"], dtype=float)
                merged_thin_centerline = bool(job.get("merged_centerline", False))
                seg3d_no_dup = ensure_open_ring(seg3d)

                # --- 얇은 두께 중심선 변환 로직 ---
                if merged_thin_centerline:
                    closed_mid = _make_seam_at_midpoint(seg3d_no_dup)
                    simplified = simplify_segment(closed_mid, float(min_spacing))
                    shifted, _ = shift_to_nearest_start(simplified, ref_point=current_ref_pt)
                    if 'st' in globals() and 'enable_fillet' in st.session_state and st.session_state.get('enable_fillet', False):
                        r_val = float(st.session_state.get('fillet_r', 20.0))
                        shifted_closed = np.vstack([ensure_open_ring(shifted), ensure_open_ring(shifted)[0]])
                        rounded = _apply_fillet_to_path(shifted_closed, r_mm=r_val, spacing_mm=min_spacing)
                        shifted, _ = shift_to_nearest_start(rounded, ref_point=current_ref_pt)
                    simplified = trim_closed_ring_tail(shifted, trim_dist)
                    simplified = simplify_segment(simplified, float(min_spacing))
                else:
                    centerline_path, is_thin = _extract_centerline_if_thin(seg3d_no_dup, max_thickness_mm=float(thin_wall_centerline_threshold_mm), ref_pt=current_ref_pt)

                    if is_thin:
                        trimmed_centerline = trim_open_line_tail(centerline_path, float(trim_dist))
                        simplified = simplify_segment(trimmed_centerline, float(min_spacing))
                    else:
                        closed_mid = _make_seam_at_midpoint(seg3d_no_dup)
                        if enable_inward_offset and float(nozzle_width) > 0:
                            closed_mid, offset_inverted = _offset_inward_closed_path(closed_mid, float(nozzle_width))
                            if offset_inverted and skip_invalid_offset:
                                continue
                        if 'st' in globals() and bool(st.session_state.get('enable_solid_infill', False)):
                            _infill_step = float(st.session_state.get('nozzle_diameter_mm', 0.0))
                            if _infill_step <= 0.0:
                                _infill_step = float(trim_dist) if float(trim_dist) > 0.0 else 30.0
                            _infill_dir_cfg = str(st.session_state.get('solid_infill_dir', 'X'))
                            _infill_lines = int(st.session_state.get('solid_infill_line_count', 0))
                            if _infill_dir_cfg == 'XY':
                                infill_path = _build_alternating_xy_infill_path(closed_mid, step_mm=_infill_step, layer_idx=zidx, line_count=_infill_lines)
                            else:
                                infill_path = _build_continuous_infill_path(closed_mid, step_mm=_infill_step, direction=_infill_dir_cfg, line_count=_infill_lines, layer_idx=zidx)
                            simplified = simplify_segment(infill_path, float(min_spacing))
                        else:
                            simplified = simplify_segment(closed_mid, float(min_spacing))
                            shifted, _ = shift_to_nearest_start(simplified, ref_point=current_ref_pt)
                            if 'st' in globals() and 'enable_fillet' in st.session_state and st.session_state.get('enable_fillet', False):
                                r_val = float(st.session_state.get('fillet_r', 20.0))
                                shifted_closed = np.vstack([ensure_open_ring(shifted), ensure_open_ring(shifted)[0]])
                                rounded = _apply_fillet_to_path(shifted_closed, r_mm=r_val, spacing_mm=min_spacing)
                                shifted, _ = shift_to_nearest_start(rounded, ref_point=current_ref_pt)
                            simplified = trim_closed_ring_tail(shifted, trim_dist)
                            simplified = simplify_segment(simplified, float(min_spacing))
                if len(simplified) < 2:
                    continue

                start = simplified[0]
                is_obj_start = (seq_print and subidx > 0 and zidx == 0 and iseg == 0)
                all_point_moves.append({
                    "is_start": True,
                    "is_obj_start": is_obj_start,
                    "safe_z": safe_z_clearance,
                    "x": float(start[0]),
                    "y": float(start[1]),
                    "z": float(print_z),
                    "dist": 0.0
                })

                for p1, p2 in zip(simplified[:-1], simplified[1:]):
                    dist = float(np.linalg.norm(p2[:2] - p1[:2]))
                    all_point_moves.append({
                        "is_start": False,
                        "is_obj_start": False,
                        "safe_z": safe_z_clearance,
                        "x": float(p2[0]),
                        "y": float(p2[1]),
                        "z": float(print_z),
                        "dist": dist
                    })

                if iseg == 0: prev_start_xy = start[:2]
                if len(simplified) > 0: current_ref_pt = simplified[-1][:2]

    total_pts = len(all_point_moves)
    if total_pts == 0:
        if m30_on: g.append("M30")
        return "\n".join(g)

    s_idx = max(1, int(custom_start_idx)) if use_custom_range else 1
    e_idx = min(total_pts, int(custom_end_idx)) if (use_custom_range and custom_end_idx is not None) else total_pts
    if s_idx > e_idx:
        s_idx, e_idx = e_idx, s_idx

    selected_moves = all_point_moves[s_idx - 1 : e_idx]
    current_z = None

    for i, mv in enumerate(selected_moves):
        px, py, pz = mv["x"], mv["y"], mv["z"]
        if current_z is None or abs(current_z - pz) > 1e-4:
            current_z = pz
            g.append(f"\n; ---------- Z = {current_z:.2f} mm ----------")

        if mv["is_obj_start"] and i == 0:
            g.append(f"; Moving to new object start at Safe Z")
            g.append(f"G00 X{px:.1f} Y{py:.1f} Z{mv['safe_z']:.1f}")

        if mv["is_start"] or i == 0:
            g.append(f"G01 F{feed}")
            if start_e_on:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f} E{start_e_val:.5f}")
            else:
                g.append(f"G01 X{px:.1f} Y{py:.1f} Z{pz:.1f}")
        else:
            if e_on:
                g.append(f"G01 X{px:.1f} Y{py:.1f} E{mv['dist'] * EXTRUSION_K:.5f}")
            else:
                g.append(f"G01 X{px:.1f} Y{py:.1f}")

    g.append(f"G01 F{feed}")
    if m30_on: g.append("M30")
    return "\n".join(g)

def _merge_thin_wall_pairs_to_centerlines(segments, max_thickness_mm: float = 0.1):
    try:
        from shapely.geometry import Polygon
    except Exception:
        return [{"seg3d": np.asarray(seg, dtype=float), "merged_centerline": False} for seg in segments]

    prepared = []
    for idx, seg3d in enumerate(segments):
        seg3d = np.asarray(seg3d, dtype=float)
        seg3d_no_dup = ensure_open_ring(seg3d)

        if len(seg3d_no_dup) < 3:
            prepared.append({
                "idx": idx,
                "seg3d": seg3d_no_dup,
                "poly": None,
                "z": float(seg3d_no_dup[0, 2]) if len(seg3d_no_dup) > 0 and seg3d_no_dup.shape[1] >= 3 else 0.0,
                "used": False,
            })
            continue

        xy = seg3d_no_dup[:, :2]
        if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
            xy = np.vstack([xy, xy[0]])

        try:
            poly = Polygon(xy)
            if poly.is_empty or (not poly.is_valid) or poly.area <= 1e-9:
                poly = None
        except Exception:
            poly = None

        prepared.append({
            "idx": idx,
            "seg3d": seg3d_no_dup,
            "poly": poly,
            "z": float(seg3d_no_dup[0, 2]) if seg3d_no_dup.shape[1] >= 3 else 0.0,
            "used": False,
        })

    order = sorted(
        range(len(prepared)),
        key=lambda k: prepared[k]["poly"].area if prepared[k]["poly"] is not None else -1.0,
        reverse=True,
    )

    merged = []
    eps = 1e-6

    for oi in order:
        outer_item = prepared[oi]
        if outer_item["used"]:
            continue

        outer_poly = outer_item["poly"]
        if outer_poly is None:
            outer_item["used"] = True
            merged.append({
                "order_key": outer_item["idx"],
                "seg3d": outer_item["seg3d"],
                "merged_centerline": False,
            })
            continue

        paired = False

        for ii in order:
            if ii == oi:
                continue

            inner_item = prepared[ii]
            if inner_item["used"]:
                continue

            inner_poly = inner_item["poly"]
            if inner_poly is None:
                continue
            if outer_poly.area <= inner_poly.area:
                continue

            try:
                if not outer_poly.buffer(eps).covers(inner_poly):
                    continue

                wall_region = outer_poly.difference(inner_poly)
                if wall_region.is_empty or wall_region.area <= eps:
                    continue

                thickness_mm = float(outer_poly.boundary.distance(inner_poly.boundary))
                if thickness_mm <= eps or thickness_mm > (float(max_thickness_mm) + 1e-6):
                    continue

                center_geom = outer_poly.buffer(-(thickness_mm / 2.0), join_style=2)
                if center_geom.is_empty:
                    continue
                if center_geom.geom_type == "MultiPolygon":
                    center_geom = max(list(center_geom.geoms), key=lambda g: g.area)
                if center_geom.geom_type != "Polygon":
                    continue

                coords = np.asarray(center_geom.exterior.coords, dtype=float)
                if coords.shape[0] < 4:
                    continue

                z_val = outer_item["z"]
                centerline = np.column_stack([
                    coords[:, 0],
                    coords[:, 1],
                    np.full(len(coords), z_val, dtype=float),
                ])

                outer_item["used"] = True
                inner_item["used"] = True
                merged.append({
                    "order_key": min(outer_item["idx"], inner_item["idx"]),
                    "seg3d": centerline,
                    "merged_centerline": True,
                })
                paired = True
                break
            except Exception:
                continue

        if not paired and not outer_item["used"]:
            outer_item["used"] = True
            merged.append({
                "order_key": outer_item["idx"],
                "seg3d": outer_item["seg3d"],
                "merged_centerline": False,
            })

    merged.sort(key=lambda item: item["order_key"])
    return merged

# =========================
# Slice path computation 
# =========================
def compute_slice_paths_with_travel(
    mesh, z_int=30.0, ref_pt_user=(0.0, 0.0), trim_dist=30.0, min_spacing=5.0,
    auto_start=False, e_on=False, seq_print=False, seq_group_inner=True,
    nozzle_width=0.0, enable_inward_offset=False, skip_invalid_offset=True,
    thin_wall_centerline_threshold_mm=0.1
) -> List[Tuple[np.ndarray, Optional[np.ndarray], bool]]:

    all_items: List[Tuple[np.ndarray, Optional[np.ndarray], bool]] = []
    prev_layer_last_end: Optional[np.ndarray] = None
    prev_start_xy = None

    if seq_print:
        raw_sub_meshes = mesh.split(only_watertight=False)
        raw_sub_meshes = sorted(raw_sub_meshes, key=lambda m: m.bounds[0][0])

        if seq_group_inner:
            groups = []
            for m in raw_sub_meshes:
                b1 = m.bounds
                placed = False
                for g_dict in groups:
                    b2 = g_dict['bounds']
                    if not (b1[1][0] < b2[0][0] - 1.0 or b1[0][0] > b2[1][0] + 1.0 or
                            b1[1][1] < b2[0][1] - 1.0 or b1[0][1] > b2[1][1] + 1.0):
                        g_dict['mesh'] = g_dict['mesh'] + m
                        g_dict['bounds'][0] = np.minimum(g_dict['bounds'][0], b1[0])
                        g_dict['bounds'][1] = np.maximum(g_dict['bounds'][1], b1[1])
                        placed = True
                        break
                if not placed:
                    groups.append({'mesh': m, 'bounds': [b1[0].copy(), b1[1].copy()]})
            sub_meshes = [g_dict['mesh'] for g_dict in groups]
        else:
            sub_meshes = raw_sub_meshes
    else:
        sub_meshes = [mesh]

    safe_z_clearance = float(mesh.bounds[1][2]) + 150.0
    highest_sliced_z = None
    for _sub_mesh in sub_meshes:
        _z_values = make_slice_z_values(_sub_mesh, z_int)
        if _z_values:
            _top_z = float(max(_z_values))
            highest_sliced_z = _top_z if highest_sliced_z is None else max(highest_sliced_z, _top_z)

    if highest_sliced_z is not None:
        highest_sliced_z += 0.5 * float(z_int)

    for sub_idx, sub_mesh in enumerate(sub_meshes):
        z_values = make_slice_z_values(sub_mesh, z_int)

        for z_idx, z in enumerate(z_values):
            display_z = z + 0.5 * float(z_int)
            sec = sub_mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            if sec is None:
                continue
            try:
                slice2D, to3D = sec.to_2D()
            except Exception:
                continue

            segments = []
            for seg in slice2D.discrete:
                seg = np.array(seg)
                seg3d = (to3D @ np.hstack([seg, np.zeros((len(seg), 1)), np.ones((len(seg), 1))]).T).T[:, :3]
                seg3d[:, 2] = display_z
                segments.append(seg3d)
            if not segments:
                continue

            segment_jobs = _merge_thin_wall_pairs_to_centerlines(segments, max_thickness_mm=float(thin_wall_centerline_threshold_mm))

            ref_pt_layer = prev_start_xy if (auto_start and prev_start_xy is not None) else np.array(ref_pt_user, dtype=float)
            current_ref_pt = ref_pt_layer.copy()

            layer_polys: List[np.ndarray] = []
            for i_seg, job in enumerate(segment_jobs):
                seg3d = np.asarray(job["seg3d"], dtype=float)
                merged_thin_centerline = bool(job.get("merged_centerline", False))
                seg3d_no_dup = ensure_open_ring(seg3d)

                # --- 얇은 두께 중심선 변환 로직 ---
                if merged_thin_centerline:
                    closed_mid = _make_seam_at_midpoint(seg3d_no_dup)
                    simplified = simplify_segment(closed_mid, float(min_spacing))
                    shifted, _ = shift_to_nearest_start(simplified, ref_point=current_ref_pt)
                    if 'st' in globals() and 'enable_fillet' in st.session_state and st.session_state.get('enable_fillet', False):
                        r_val = float(st.session_state.get('fillet_r', 20.0))
                        shifted_closed = np.vstack([ensure_open_ring(shifted), ensure_open_ring(shifted)[0]])
                        rounded = _apply_fillet_to_path(shifted_closed, r_mm=r_val, spacing_mm=min_spacing)
                        shifted, _ = shift_to_nearest_start(rounded, ref_point=current_ref_pt)
                    simplified = trim_closed_ring_tail(shifted, trim_dist)
                    simplified = simplify_segment(simplified, float(min_spacing))
                else:
                    centerline_path, is_thin = _extract_centerline_if_thin(seg3d_no_dup, max_thickness_mm=float(thin_wall_centerline_threshold_mm), ref_pt=current_ref_pt)

                    if is_thin:
                        trimmed_centerline = trim_open_line_tail(centerline_path, float(trim_dist))
                        simplified = simplify_segment(trimmed_centerline, float(min_spacing))
                    else:
                        closed_mid = _make_seam_at_midpoint(seg3d_no_dup)
                        if enable_inward_offset and float(nozzle_width) > 0:
                            closed_mid, offset_inverted = _offset_inward_closed_path(closed_mid, float(nozzle_width))
                            if offset_inverted and skip_invalid_offset:
                                start_pt = closed_mid[0]
                                continue
                        if 'st' in globals() and bool(st.session_state.get('enable_solid_infill', False)):
                            _infill_step = float(st.session_state.get('nozzle_diameter_mm', 0.0))
                            if _infill_step <= 0.0:
                                _infill_step = float(trim_dist) if float(trim_dist) > 0.0 else 30.0
                            _infill_dir_cfg = str(st.session_state.get('solid_infill_dir', 'X'))
                            _infill_lines = int(st.session_state.get('solid_infill_line_count', 0))
                            if _infill_dir_cfg == 'XY':
                                infill_path = _build_alternating_xy_infill_path(closed_mid, step_mm=_infill_step, layer_idx=z_idx, line_count=_infill_lines)
                            else:
                                infill_path = _build_continuous_infill_path(closed_mid, step_mm=_infill_step, direction=_infill_dir_cfg, line_count=_infill_lines, layer_idx=z_idx)
                            simplified = simplify_segment(infill_path, float(min_spacing))
                        else:
                            simplified = simplify_segment(closed_mid, float(min_spacing))
                            shifted, _ = shift_to_nearest_start(simplified, ref_point=current_ref_pt)
                            if 'st' in globals() and 'enable_fillet' in st.session_state and st.session_state.get('enable_fillet', False):
                                r_val = float(st.session_state.get('fillet_r', 20.0))
                                shifted_closed = np.vstack([ensure_open_ring(shifted), ensure_open_ring(shifted)[0]])
                                rounded = _apply_fillet_to_path(shifted_closed, r_mm=r_val, spacing_mm=min_spacing)
                                shifted, _ = shift_to_nearest_start(rounded, ref_point=current_ref_pt)
                            simplified = trim_closed_ring_tail(shifted, trim_dist)
                            simplified = simplify_segment(simplified, float(min_spacing))
                if len(simplified) < 2:
                    continue

                layer_polys.append(simplified.copy())
                if i_seg == 0:
                    prev_start_xy = simplified[0][:2]

            if not layer_polys:
                continue

            first_poly_start = layer_polys[0][0]
            if prev_layer_last_end is not None:
                prev_z = float(prev_layer_last_end[2])
                prev_was_top_group = (highest_sliced_z is not None) and (abs(prev_z - float(highest_sliced_z)) <= 1e-6)
                if prev_was_top_group:
                    safe_prev = prev_layer_last_end.copy(); safe_prev[2] = safe_z_clearance
                    safe_next = first_poly_start.copy(); safe_next[2] = safe_z_clearance
                    travel_up = np.vstack([prev_layer_last_end, safe_prev])
                    travel_xy = np.vstack([safe_prev, safe_next])
                    travel_down = np.vstack([safe_next, first_poly_start])
                    all_items.append((travel_up, np.array([0.0, 0.0]) if e_on else None, True))
                    all_items.append((travel_xy, np.array([0.0, 0.0]) if e_on else None, True))
                    all_items.append((travel_down, np.array([0.0, 0.0]) if e_on else None, True))
                else:
                    travel = np.vstack([prev_layer_last_end, first_poly_start])
                    all_items.append((travel, np.array([0.0, 0.0]) if e_on else None, True))

            for i_seg in range(len(layer_polys)):
                poly = layer_polys[i_seg]
                if e_on:
                    e_vals = [0.0]
                    total = 0.0
                    for p1, p2 in zip(poly[:-1], poly[1:]):
                        dist = np.linalg.norm(p2[:2] - p1[:2])
                        total += dist * EXTRUSION_K
                        e_vals.append(total)
                    all_items.append((poly, np.array(e_vals), False))
                else:
                    all_items.append((poly, None, False))

                if i_seg < len(layer_polys) - 1:
                    nxt = layer_polys[i_seg + 1]
                    travel_intra = np.vstack([poly[-1], nxt[0]])
                    all_items.append((travel_intra, np.array([0.0, 0.0]) if e_on else None, True))

            prev_layer_last_end = layer_polys[-1][-1]


    return all_items

def _collect_layer_z_values(segments: List[Tuple[np.ndarray, np.ndarray, bool, bool]], tol: float = 1e-6) -> List[float]:
    zs: List[float] = []
    for p1, p2, is_travel, is_extruding in segments:
        if not is_extruding:
            continue
        zmid = float((p1[2] + p2[2]) * 0.5)
        if not zs or abs(zmid - zs[-1]) > tol:
            zs.append(zmid)
    return zs


def _filter_segments_by_layer_range(segments: List[Tuple[np.ndarray, np.ndarray, bool, bool]], layer_start: int, layer_end: int, tol: float = 1e-6):
    if not segments:
        return []
    zs = _collect_layer_z_values(segments, tol=tol)
    if not zs:
        return []
    n_layers = len(zs)
    layer_start = max(1, min(int(layer_start), n_layers))
    layer_end = max(layer_start, min(int(layer_end), n_layers))
    z_lo = zs[layer_start - 1]
    z_hi = zs[layer_end - 1]
    out = []
    for p1, p2, is_travel, is_extruding in segments:
        zmid = float((p1[2] + p2[2]) * 0.5)
        if is_extruding:
            if z_lo - tol <= zmid <= z_hi + tol:
                out.append((p1, p2, is_travel, is_extruding))
        else:
            z1 = float(p1[2]); z2 = float(p2[2])
            if (z_lo - tol <= z1 <= z_hi + tol) or (z_lo - tol <= z2 <= z_hi + tol):
                out.append((p1, p2, is_travel, is_extruding))
    return out


def _build_buffers_from_segments_subset(segments, travel_mode: str = 'solid'):
    reset_anim_buffers()
    buf = st.session_state.paths_anim_buf
    for p1, p2, is_travel, _ in segments:
        if is_travel:
            if travel_mode == 'hidden':
                continue
            key = 'dot' if travel_mode == 'dotted' else 'solid'
        else:
            key = 'solid'
        buf[key]['x'].extend([float(p1[0]), float(p2[0]), None])
        buf[key]['y'].extend([float(p1[1]), float(p2[1]), None])
        buf[key]['z'].extend([float(p1[2]), float(p2[2]), None])
    buf['built_upto'] = len(segments)
    buf['stride'] = 1
def items_to_segments(items: List[Tuple[np.ndarray, Optional[np.ndarray], bool]], e_on: bool
) -> List[Tuple[np.ndarray, np.ndarray, bool, bool]]:
    segs: List[Tuple[np.ndarray, np.ndarray, bool, bool]] = []
    if not items:
        return segs
    for poly, e_vals, is_travel in items:
        if poly is None or len(poly) < 2:
            continue
        if e_on and e_vals is not None:
            for p1, p2, e1, e2 in zip(poly[:-1], poly[1:], e_vals[:-1], e_vals[1:]):
                is_extruding = (e2 - e1) > 1e-12 and (not is_travel)
                segs.append((p1, p2, is_travel, is_extruding))
        else:
            for p1, p2 in zip(poly[:-1], poly[1:]):
                is_extruding = (not is_travel)
                segs.append((p1, p2, is_travel, is_extruding))
    return segs

def compute_layer_length_for_index(
    segments: List[Tuple[np.ndarray, np.ndarray, bool, bool]],
    upto_idx: int
) -> Tuple[Optional[float], Optional[float]]:
    if not segments or upto_idx <= 0:
        return None, None

    N = len(segments)
    upto = min(max(int(upto_idx), 0), N)

    layer_z = None
    for i in range(upto - 1, -1, -1):
        p1, p2, is_travel, is_extruding = segments[i]
        if is_extruding:
            layer_z = float((p1[2] + p2[2]) * 0.5)
            break
    if layer_z is None:
        return None, None

    total_len = 0.0
    for p1, p2, is_travel, is_extruding in segments:
        if not is_extruding:
            continue
        zmid = float((p1[2] + p2[2]) * 0.5)
        if abs(zmid - layer_z) < 1e-6:
            total_len += float(np.linalg.norm(p2[:2] - p1[:2]))

    return layer_z, total_len if total_len > 0 else None

# === 누적 렌더 버퍼 ===
def reset_anim_buffers():
    st.session_state.paths_anim_buf = {
        "solid": {"x": [], "y": [], "z": []},
        "dot":   {"x": [], "y": [], "z": []},
        "off_l": {"x": [], "y": [], "z": []},
        "off_r": {"x": [], "y": [], "z": []},
        "caps":  {"x": [], "y": [], "z": []},
        "built_upto": 0,
        "stride": 1,
    }

def ensure_anim_buffers():
    if "paths_anim_buf" not in st.session_state or not isinstance(st.session_state.paths_anim_buf, dict):
        reset_anim_buffers()

def append_segments_to_buffers(segments, start_idx, end_idx, stride=1):
    buf = st.session_state.paths_anim_buf
    travel_mode = st.session_state.get("paths_travel_mode", "solid")
    for i in range(start_idx, end_idx, max(1, int(stride))):
        p1, p2, is_travel, _ = segments[i]
        if is_travel:
            if travel_mode == "hidden":
                continue
            elif travel_mode == "dotted":
                buf["dot"]["x"].extend([float(p1[0]), float(p2[0]), None])
                buf["dot"]["y"].extend([float(p1[1]), float(p2[1]), None])
                buf["dot"]["z"].extend([float(p1[2]), float(p2[2]), None])
            else:
                buf["solid"]["x"].extend([float(p1[0]), float(p2[0]), None])
                buf["solid"]["y"].extend([float(p1[1]), float(p2[1]), None])
                buf["solid"]["z"].extend([float(p1[2]), float(p2[2]), None])
        else:
            buf["solid"]["x"].extend([float(p1[0]), float(p2[0]), None])
            buf["solid"]["y"].extend([float(p1[1]), float(p2[1]), None])
            buf["solid"]["z"].extend([float(p1[2]), float(p2[2]), None])
    buf["built_upto"] = end_idx
    buf["stride"] = max(1, int(stride))

def rebuild_buffers_to(segments, upto, stride=1):
    reset_anim_buffers()
    if upto > 0:
        append_segments_to_buffers(segments, 0, upto, stride=stride)

def compute_offsets_into_buffers(
    segments, upto, half_width, include_travel_climb: bool = False, climb_z_thresh: float = 1e-6
):
    buf = st.session_state.paths_anim_buf
    buf["off_l"] = {"x": [], "y": [], "z": []}
    buf["off_r"] = {"x": [], "y": [], "z": []}
    if half_width <= 0 or upto <= 0:
        return

    prev_tan = None
    N = min(upto, len(segments))
    for i in range(N):
        p1, p2, is_travel, is_extruding = segments[i]
        use_this = False
        if (not is_travel) and is_extruding:
            use_this = True
        elif include_travel_climb:
            dz = float(p2[2] - p1[2])
            if abs(dz) > climb_z_thresh:
                use_this = True

        if not use_this:
            dx = float(p2[0] - p1[0]); dy = float(p2[1] - p1[1])
            nrm = (dx*dx + dy*dy) ** 0.5
            if nrm > 1e-12:
                prev_tan = (dx/nrm, dy/nrm)
            continue

        dx = float(p2[0] - p1[0]); dy = float(p2[1] - p1[1])
        nrm = (dx*dx + dy*dy) ** 0.5
        if nrm > 1e-12:
            tx, ty = dx/nrm, dy/nrm
            prev_tan = (tx, ty)
        else:
            if prev_tan is None:
                prev_tan = (1.0, 0.0)
            tx, ty = prev_tan

        nx, ny = -ty, tx

        l1 = (float(p1[0] + nx*half_width), float(p1[1] + ny*half_width), float(p1[2]))
        l2 = (float(p2[0] + nx*half_width), float(p2[1] + ny*half_width), float(p2[2]))
        r1 = (float(p1[0] - nx*half_width), float(p1[1] - ny*half_width), float(p1[2]))
        r2 = (float(p2[0] - nx*half_width), float(p2[1] - ny*half_width), float(p2[2]))

        buf["off_l"]["x"].extend([l1[0], l2[0], None]); buf["off_l"]["y"].extend([l1[1], l2[1], None]); buf["off_l"]["z"].extend([l1[2], l2[2], None])
        buf["off_r"]["x"].extend([r1[0], r2[0], None]); buf["off_r"]["y"].extend([r1[1], r2[1], None]); buf["off_r"]["z"].extend([r1[2], r2[2], None])

def add_global_endcaps_into_buffers(segments, upto, half_width, samples=32, store_caps=False):
    if half_width <= 0 or upto <= 0 or len(segments) == 0:
        return

    first_idx = None
    last_idx = None
    N = min(upto, len(segments))

    for i in range(N):
        p1, p2, is_travel, is_extruding = segments[i]
        if (not is_travel) and is_extruding:
            first_idx = i
            break
    for i in range(N - 1, -1, -1):
        p1, p2, is_travel, is_extruding = segments[i]
        if (not is_travel) and is_extruding:
            last_idx = i
            break
    if first_idx is None or last_idx is None:
        return

    buf = st.session_state.paths_anim_buf

    def _append_arc(center, t_unit, n_unit, z, sign_t, steps):
        s = sign_t * t_unit
        thetas = np.linspace(0.0, np.pi, int(max(8, steps)))
        xs = center[0] + half_width*(n_unit[0]*np.cos(thetas) + s[0]*np.sin(thetas))
        ys = center[1] + half_width*(n_unit[1]*np.cos(thetas) + s[1]*np.sin(thetas))
        zs = np.full_like(xs, float(z))

        if len(buf["off_l"]["x"]) > 0 and buf["off_l"]["x"][-1] is not None:
            buf["off_l"]["x"].append(None); buf["off_l"]["y"].append(None); buf["off_l"]["z"].append(None)
        buf["off_l"]["x"].extend(xs.tolist() + [None])
        buf["off_l"]["y"].extend(ys.tolist() + [None])
        buf["off_l"]["z"].extend(zs.tolist() + [None])

        if store_caps:
            if len(buf["caps"]["x"]) > 0 and buf["caps"]["x"][-1] is not None:
                buf["caps"]["x"].append(None); buf["caps"]["y"].append(None); buf["caps"]["z"].append(None)
            buf["caps"]["x"].extend(xs.tolist() + [None])
            buf["caps"]["y"].extend(ys.tolist() + [None])
            buf["caps"]["z"].extend(zs.tolist() + [None])

    p1, p2, _, _ = segments[first_idx]
    dx = float(p2[0] - p1[0]); dy = float(p2[1] - p1[1]); nrm = (dx*dx + dy*dy) ** 0.5
    if nrm > 1e-12:
        t_unit = np.array([dx/nrm, dy/nrm], dtype=float)
        n_unit = np.array([-t_unit[1], t_unit[0]], dtype=float)
        _append_arc((float(p1[0]), float(p1[1])), t_unit, n_unit, float(p1[2]), sign_t=-1.0, steps=samples)

    p1, p2, _, _ = segments[last_idx]
    dx = float(p2[0] - p1[0]); dy = float(p2[1] - p1[1]); nrm = (dx*dx + dy*dy) ** 0.5
    if nrm > 1e-12:
        t_unit = np.array([dx/nrm, dy/nrm], dtype=float)
        n_unit = np.array([-t_unit[1], t_unit[0]], dtype=float)
        _append_arc((float(p2[0]), float(p2[1])), t_unit, n_unit, float(p2[2]), sign_t=+1.0, steps=samples)

def make_base_fig(height=820) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                               line=dict(width=4, dash="solid", color=PATH_COLOR_DEFAULT),
                               showlegend=False))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                               line=dict(width=4, dash="dot", color="#FF0000"),
                               showlegend=False))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                               line=dict(width=4, dash="solid", color=OFFSET_DARK_GRAY),
                               showlegend=False))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                               line=dict(width=4, dash="solid", color=OFFSET_DARK_GRAY),
                               showlegend=False))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                               line=dict(width=6, dash="solid", color=CAP_COLOR),
                               name="Caps Emphasis", showlegend=False))
    fig.add_trace(go.Mesh3d(
        x=[], y=[], z=[], i=[], j=[], k=[],
        color="#B89F7D", opacity=0.45, flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.85, roughness=0.9, specular=0.1),
        name="Floor STL", showlegend=False, hoverinfo="skip",
    ))
    fig.update_layout(
        scene=dict(aspectmode="data", camera=dict(projection=dict(type="orthographic"))),
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        uirevision="keep", transition={'duration': 0}
    )
    return fig

def ensure_traces(fig: go.Figure, want=6):
    def add_solid():
        fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                                   line=dict(width=4, dash="solid", color=PATH_COLOR_DEFAULT),
                                   showlegend=False))
    def add_dot():
        fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                                   line=dict(width=4, dash="dot", color="#FF0000"),
                                   showlegend=False))
    def add_off():
        fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                                   line=dict(width=4, dash="solid", color=OFFSET_DARK_GRAY),
                                   showlegend=False))
    def add_caps():
        fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines",
                                   line=dict(width=6, dash="solid", color=CAP_COLOR),
                                   showlegend=False))
    def add_floor():
        fig.add_trace(go.Mesh3d(
            x=[], y=[], z=[], i=[], j=[], k=[],
            color="#B89F7D", opacity=0.45, flatshading=True,
            lighting=dict(ambient=0.6, diffuse=0.85, roughness=0.9, specular=0.1),
            name="Floor STL", showlegend=False, hoverinfo="skip",
        ))
    while len(fig.data) < want:
        n = len(fig.data)
        if n == 0: add_solid()
        elif n == 1: add_dot()
        elif n in (2, 3): add_off()
        elif n == 4: add_caps()
        else: add_floor()

def update_fig_with_buffers(fig: go.Figure, show_offsets: bool, show_caps: bool, segments_for_hover=None):
    ensure_traces(fig, want=5)
    buf = st.session_state.paths_anim_buf

    apply_on = bool(st.session_state.get("apply_offsets_flag", False))
    center_color = PATH_COLOR_LIGHT if apply_on else PATH_COLOR_DEFAULT
    fig.data[0].line.color = center_color
    fig.data[1].line.color = "#FF0000"

    fig.data[2].line.color = OFFSET_DARK_GRAY; fig.data[2].line.width = 4
    fig.data[3].line.color = OFFSET_DARK_GRAY; fig.data[3].line.width = 4

    fig.data[0].x = buf["solid"]["x"]; fig.data[0].y = buf["solid"]["y"]; fig.data[0].z = buf["solid"]["z"]
    fig.data[1].x = buf["dot"]["x"];   fig.data[1].y = buf["dot"]["y"];   fig.data[1].z = buf["dot"]["z"]

    if segments_for_hover is not None:
        layer_map = _collect_layer_z_values(segments_for_hover)
        def _layer_no(zv):
            for idx, zz in enumerate(layer_map, start=1):
                if abs(float(zv) - float(zz)) < 1e-6:
                    return idx
            return None
        solid_cd = []
        dot_cd = []
        travel_mode = st.session_state.get("paths_travel_mode", "solid")
        for p1, p2, is_travel, is_extruding in segments_for_hover:
            zmid = float((p1[2] + p2[2]) * 0.5)
            lno = _layer_no(zmid)
            row = [[lno], [lno], [None]]
            if is_travel:
                if travel_mode == "hidden":
                    continue
                dot_cd.extend(row if travel_mode == "dotted" else [])
                solid_cd.extend(row if travel_mode != "dotted" else [])
            else:
                solid_cd.extend(row)
        fig.data[0].customdata = solid_cd
        fig.data[1].customdata = dot_cd
        fig.data[0].hovertemplate = "X=%{x:.3f}<br>Y=%{y:.3f}<br>Z=%{z:.3f}<br>레이어=%{customdata[0]}<extra></extra>"
        fig.data[1].hovertemplate = "X=%{x:.3f}<br>Y=%{y:.3f}<br>Z=%{z:.3f}<br>레이어=%{customdata[0]}<extra></extra>"

    if show_offsets:
        fig.data[2].x = buf["off_l"]["x"]; fig.data[2].y = buf["off_l"]["y"]; fig.data[2].z = buf["off_l"]["z"]
        fig.data[3].x = buf["off_r"]["x"]; fig.data[3].y = buf["off_r"]["y"]; fig.data[3].z = buf["off_r"]["z"]
    else:
        fig.data[2].x = []; fig.data[2].y = []; fig.data[2].z = []
        fig.data[3].x = []; fig.data[3].y = []; fig.data[3].z = []

    if show_caps:
        fig.data[4].x = buf["caps"]["x"]; fig.data[4].y = buf["caps"]["y"]; fig.data[4].z = buf["caps"]["z"]
    else:
        fig.data[4].x = []; fig.data[4].y = []; fig.data[4].z = []
    ensure_traces(fig, want=6)
    fm_vis = st.session_state.get("floor_mesh")
    if fm_vis is not None and bool(st.session_state.get("floor_show_in_3d", True)) and len(fm_vis.faces) > 0:
        fv = fm_vis.vertices
        ff = fm_vis.faces
        fig.data[5].x = fv[:, 0]; fig.data[5].y = fv[:, 1]; fig.data[5].z = fv[:, 2]
        fig.data[5].i = ff[:, 0]; fig.data[5].j = ff[:, 1]; fig.data[5].k = ff[:, 2]
    else:
        fig.data[5].x = []; fig.data[5].y = []; fig.data[5].z = []
        fig.data[5].i = []; fig.data[5].j = []; fig.data[5].k = []

# ======= 치수 계산 유틸 =======
def _bbox_from_buffer(buf_dict):
    try:
        xs = [float(v) for v in buf_dict["x"] if v is not None]
        ys = [float(v) for v in buf_dict["y"] if v is not None]
        if len(xs) == 0 or len(ys) == 0:
            return None
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return {"x_min": x_min, "x_max": x_max, "x_len": x_max - x_min,
                "y_min": y_min, "y_max": y_max, "y_len": y_max - y_min}
    except Exception:
        return None

def _last_z_from_buffer(buf_dict):
    try:
        for v in reversed(buf_dict.get("z", [])):
            if v is not None:
                return float(v)
    except Exception:
        pass
    return None

def _fmt_dims_block_html(title, bbox, z_single: Optional[float]) -> str:
    if bbox is None:
        return f"<div class='dims-block'><b>{title}</b>\nX=(-)\nY=(-)\nZ=(-)</div>"
    xm, xM, xl = bbox["x_min"], bbox["x_max"], bbox["x_len"]
    ym, yM, yl = bbox["y_min"], bbox["y_max"], bbox["y_len"]
    z_txt = "-" if z_single is None else f"{z_single:.3f}"
    return ("<div class='dims-block'>"
            f"<b>{title}</b>\n"
            f"X=({xm:.3f}→{xM:.3f}, Δ{xl:.3f})\n"
            f"Y=({ym:.3f}→{yM:.3f}, Δ{yl:.3f})\n"
            f"Z=({z_txt})"
            "</div>")

# =========================
# Session init
# =========================
if "mesh" not in st.session_state:
    st.session_state.mesh = None
if "paths_items" not in st.session_state:
    st.session_state.paths_items = None
if "gcode_text" not in st.session_state:
    st.session_state.gcode_text = None
if "base_name" not in st.session_state:
    st.session_state.base_name = "output"

if "show_rapid_panel" not in st.session_state:
    st.session_state.show_rapid_panel = False
if "rapid_rx" not in st.session_state:
    st.session_state.rapid_rx = 0.0
if "rapid_ry" not in st.session_state:
    st.session_state.rapid_ry = 0.0
if "rapid_rz" not in st.session_state:
    st.session_state.rapid_rz = 0.0
if "rapid_text" not in st.session_state:
    st.session_state.rapid_text = None

if "paths_scrub" not in st.session_state:
    st.session_state.paths_scrub = 0
if "paths_travel_mode" not in st.session_state:
    st.session_state.paths_travel_mode = "solid"
if "paths_scrub_input" not in st.session_state:
    st.session_state.paths_scrub_input = 0
if "paths_scrub_slider" not in st.session_state:
    st.session_state.paths_scrub_slider = 0
if "layer_view_start_input" not in st.session_state:
    st.session_state.layer_view_start_input = 1
if "layer_view_end_input" not in st.session_state:
    st.session_state.layer_view_end_input = 1


def _sync_scrub_from_slider():
    st.session_state.paths_scrub = int(st.session_state.get("paths_scrub_slider", 0))
    st.session_state.paths_scrub_input = int(st.session_state.paths_scrub)


def _sync_scrub_from_input(max_segments: int):
    v = int(clamp(st.session_state.get("paths_scrub_input", 0), 0, max_segments))
    st.session_state.paths_scrub = v
    st.session_state.paths_scrub_slider = v
    st.session_state.paths_scrub_input = v


def _sync_layer_inputs(max_layer_no: int):
    s = int(clamp(st.session_state.get("layer_view_start_input", 1), 1, max_layer_no))
    e_raw = int(st.session_state.get("layer_view_end_input", s))
    e = int(clamp(e_raw, s, max_layer_no))
    st.session_state["layer_view_start"] = s
    st.session_state["layer_view_end"] = e


def _triangulate_polygon_2d(poly: Polygon):
    """경계 정점을 추가/변경하지 않고 입력 폴리곤의 정확한 정점만으로 2D 삼각분할(측면 벽과 정점 100% 일치)."""
    from shapely.ops import triangulate
    if poly.is_empty or poly.area <= 1e-9:
        return []
    tris_2d = []
    try:
        from shapely import constrained_delaunay_triangles
        cdt = constrained_delaunay_triangles(poly)
        geoms = list(cdt.geoms) if hasattr(cdt, "geoms") else [cdt]
        for t in geoms:
            if t.geom_type == "Polygon" and not t.is_empty and t.area > 1e-9:
                if poly.covers(t.representative_point()):
                    tris_2d.append(np.asarray(t.exterior.coords[:3], dtype=float))
    except Exception:
        tris_2d = []
    if not tris_2d:
        for t in triangulate(poly):
            if t.geom_type == "Polygon" and not t.is_empty and t.area > 1e-9:
                if poly.contains(t.centroid):
                    tris_2d.append(np.asarray(t.exterior.coords[:3], dtype=float))
    return tris_2d


def _resample_closed_ring_uniform(coords, n_samples: int = 256, ref_pt=None, want_ccw: bool = True) -> np.ndarray:
    """폐곡선 링을 균일 리샘플링하되, X/Y 절단면과 곡면 프로파일이 만나는 급격한 코너(25도 이상) 정점을 정확히 보존(스냅)."""
    pts = np.asarray(coords, dtype=float)[:, :2]
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=float)
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts = np.vstack([pts, pts[0]])
    area2 = float(np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1]))
    if (area2 > 0.0) != want_ccw:
        pts = pts[::-1]

    # 중복 연속점 제거
    clean = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - clean[-1]) > 1e-7:
            clean.append(p)
    if len(clean) < 4:
        return np.zeros((0, 2), dtype=float)
    pts = np.asarray(clean, dtype=float)
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-7:
        pts = np.vstack([pts, pts[0]])

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(seg_lens))
    if total <= 1e-9:
        return np.zeros((0, 2), dtype=float)

    # 급격한 코너(절단면-프로파일 접합 모서리 등) 검출
    n_v = len(pts) - 1
    corners = []
    for k in range(n_v):
        v_prev = pts[k] - pts[(k - 1) % n_v]
        v_next = pts[(k + 1) % n_v] - pts[k]
        l1, l2 = float(np.linalg.norm(v_prev)), float(np.linalg.norm(v_next))
        if l1 > 1e-7 and l2 > 1e-7:
            cos_a = float(np.clip(np.dot(v_prev, v_next) / (l1 * l2), -1.0, 1.0))
            if cos_a < 0.906:  # 약 25도 이상 꺾이는 코너
                corners.append(pts[k].copy())

    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total, n_samples, endpoint=False)
    out = np.zeros((n_samples, 2), dtype=float)
    j = 0
    for idx, t in enumerate(targets):
        while j < len(seg_lens) - 1 and cum[j + 1] <= t:
            j += 1
        d = seg_lens[j]
        alpha = (t - cum[j]) / d if d > 1e-12 else 0.0
        out[idx] = pts[j] * (1.0 - alpha) + pts[j + 1] * alpha

    # 검출된 코너를 가장 가까운 리샘플링 정점에 정확히 스냅해 절단면-프로파일 모서리 왜곡/구멍 방지
    used = set()
    for c_pt in corners:
        dists = np.linalg.norm(out - c_pt, axis=1)
        idx_min = int(np.argmin(dists))
        if idx_min not in used:
            out[idx_min] = c_pt
            used.add(idx_min)

    if ref_pt is not None:
        dists = np.linalg.norm(out - np.asarray(ref_pt, dtype=float)[:2], axis=1)
        shift = int(np.argmin(dists))
    else:
        shift = int(np.lexsort((out[:, 1], out[:, 0]))[0])
    if shift > 0:
        out = np.roll(out, -shift, axis=0)
    return out


def _largest_polygon(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type == "MultiPolygon":
        valid = [x for x in g.geoms if not x.is_empty and x.area > 1e-6]
        return max(valid, key=lambda x: x.area) if valid else None
    if g.geom_type == "Polygon" and g.area > 1e-6:
        return g
    return None


def _round_polygon_corners(poly, r_mm: float):
    r = max(float(r_mm), 0.0)
    if r <= 1e-6 or poly is None or poly.is_empty:
        return poly
    try:
        res = poly.buffer(-r, join_style=1).buffer(r, join_style=1)
        res = res.buffer(r, join_style=1).buffer(-r, join_style=1)
        res = _largest_polygon(res)
        return res if res is not None else poly
    except Exception:
        return poly


def _add_cap_faces(verts, faces, geom_all, z_cap: float, is_bottom: bool):
    if geom_all is None or geom_all.is_empty:
        return
    v_idx = len(verts)
    geoms = [geom_all] if geom_all.geom_type == "Polygon" else list(getattr(geom_all, "geoms", []))
    for g in geoms:
        if g.geom_type != "Polygon" or g.is_empty:
            continue
        for tri in _triangulate_polygon_2d(g):
            p0, p1, p2 = tri[0], tri[1], tri[2]
            cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if cross < 0:
                p1, p2 = p2, p1
            if is_bottom:
                p1, p2 = p2, p1
            verts.extend([[p0[0], p0[1], z_cap], [p1[0], p1[1], z_cap], [p2[0], p2[1], z_cap]])
            faces.append([v_idx, v_idx + 1, v_idx + 2])
            v_idx += 3


def _ring_to_valid_polygon(ring_xy: np.ndarray, hole_xy: Optional[np.ndarray] = None):
    try:
        p = Polygon(ring_xy, [hole_xy] if hole_xy is not None else None)
        if not p.is_valid:
            p = p.buffer(0)
        return p
    except Exception:
        return None


def _build_loft_mesh_from_polys(
    z_poly_list,
    n_samples: int = 256,
    solid_fill: bool = True,
    shell_thickness_mm: float = 15.0,
    include_bottom: bool = True,
    include_top: bool = True,
) -> Optional[trimesh.Trimesh]:
    if not z_poly_list or len(z_poly_list) < 2:
        return None

    outer_layers = []
    prev_pt = None
    for z_val, poly in z_poly_list:
        p = _largest_polygon(poly)
        if p is None:
            continue
        ring = _resample_closed_ring_uniform(p.exterior.coords, n_samples=n_samples, ref_pt=prev_pt, want_ccw=True)
        if len(ring) != n_samples:
            continue
        prev_pt = ring[0].copy()
        outer_layers.append((float(z_val), ring, p))

    if len(outer_layers) < 2:
        return None

    verts, faces = [], []
    L = len(outer_layers)
    for z_val, ring, _ in outer_layers:
        for pt in ring:
            verts.append([float(pt[0]), float(pt[1]), float(z_val)])
    for li in range(L - 1):
        b0, b1 = li * n_samples, (li + 1) * n_samples
        for i in range(n_samples):
            inx = (i + 1) % n_samples
            faces.append([b0 + i, b0 + inx, b1 + inx])
            faces.append([b0 + i, b1 + inx, b1 + i])

    def _interp_outer_poly_at_z(z_target: float):
        for z_val, _, p_out in outer_layers:
            if abs(z_val - z_target) <= 1e-6:
                return p_out
        for k in range(len(outer_layers) - 1):
            za, ra, _ = outer_layers[k]
            zb, rb, _ = outer_layers[k + 1]
            if za - 1e-6 <= z_target <= zb + 1e-6:
                dz = zb - za
                alpha = float(np.clip((z_target - za) / dz, 0.0, 1.0)) if dz > 1e-9 else 0.0
                r_interp = (1.0 - alpha) * ra + alpha * rb
                return _largest_polygon(_ring_to_valid_polygon(r_interp))
        return None

    use_hollow = (not bool(solid_fill)) and float(shell_thickness_mm) > 0.5
    cav_layers = []
    if use_hollow:
        thk = float(shell_thickness_mm)
        z0, zt = outer_layers[0][0], outer_layers[-1][0]
        z_min_c = z0 + (thk if include_bottom else 0.0)
        z_max_c = zt - (thk if include_top else 0.0)
        if z_max_c > z_min_c + 0.5:
            cav_source = []
            p_bot_c = _interp_outer_poly_at_z(z_min_c)
            if p_bot_c is not None:
                cav_source.append((z_min_c, p_bot_c))
            for z_val, _, p_out in outer_layers:
                if z_min_c + 1e-6 < z_val < z_max_c - 1e-6:
                    cav_source.append((z_val, p_out))
            p_top_c = _interp_outer_poly_at_z(z_max_c)
            if p_top_c is not None:
                cav_source.append((z_max_c, p_top_c))

            prev_in = None
            for z_val, p_out in cav_source:
                p_cav = _largest_polygon(p_out.buffer(-thk, join_style=2))
                if p_cav is None:
                    continue
                r_cav = _resample_closed_ring_uniform(p_cav.exterior.coords, n_samples=n_samples, ref_pt=prev_in, want_ccw=True)
                if len(r_cav) != n_samples:
                    continue
                prev_in = r_cav[0].copy()
                cav_layers.append((z_val, r_cav, p_cav))
        if len(cav_layers) < 2:
            use_hollow = False

    p_out_bot = _ring_to_valid_polygon(outer_layers[0][1])
    p_out_top = _ring_to_valid_polygon(outer_layers[-1][1])

    if use_hollow:
        off = len(verts)
        Lc = len(cav_layers)
        for z_val, r_cav, _ in cav_layers:
            for pt in r_cav:
                verts.append([float(pt[0]), float(pt[1]), float(z_val)])
        for li in range(Lc - 1):
            b0, b1 = off + li * n_samples, off + (li + 1) * n_samples
            for i in range(n_samples):
                inx = (i + 1) % n_samples
                faces.append([b0 + i, b1 + inx, b0 + inx])
                faces.append([b0 + i, b1 + i, b1 + inx])

        p_cav_bot = _ring_to_valid_polygon(cav_layers[0][1])
        p_cav_top = _ring_to_valid_polygon(cav_layers[-1][1])

        if include_bottom:
            _add_cap_faces(verts, faces, p_out_bot, outer_layers[0][0], is_bottom=True)
            _add_cap_faces(verts, faces, p_cav_bot, cav_layers[0][0], is_bottom=False)
        else:
            rim_bot = _ring_to_valid_polygon(outer_layers[0][1], hole_xy=cav_layers[0][1])
            _add_cap_faces(verts, faces, rim_bot, outer_layers[0][0], is_bottom=True)

        if include_top:
            _add_cap_faces(verts, faces, p_out_top, outer_layers[-1][0], is_bottom=False)
            _add_cap_faces(verts, faces, p_cav_top, cav_layers[-1][0], is_bottom=True)
        else:
            rim_top = _ring_to_valid_polygon(outer_layers[-1][1], hole_xy=cav_layers[-1][1])
            _add_cap_faces(verts, faces, rim_top, outer_layers[-1][0], is_bottom=False)
    else:
        if include_bottom:
            _add_cap_faces(verts, faces, p_out_bot, outer_layers[0][0], is_bottom=True)
        if include_top:
            _add_cap_faces(verts, faces, p_out_top, outer_layers[-1][0], is_bottom=False)

    if not faces:
        return None
    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=float), faces=np.asarray(faces, dtype=np.int64), process=True)
    try:
        m.merge_vertices()
    except Exception:
        pass
    return m


def _transform_z_polys(z_poly_list, center_xy, rz_deg: float, dx: float, dy: float, dz: float):
    from shapely.affinity import rotate, translate
    out = []
    cx, cy = float(center_xy[0]), float(center_xy[1])
    for z_val, poly in z_poly_list:
        p = poly
        if abs(float(rz_deg)) > 1e-9:
            p = rotate(p, float(rz_deg), origin=(cx, cy), use_radians=False)
        if abs(float(dx)) > 1e-9 or abs(float(dy)) > 1e-9:
            p = translate(p, xoff=float(dx), yoff=float(dy))
        out.append((float(z_val) + float(dz), p))
    return out


def _split_z_polys_at_z(z_poly_list, cut_z: float):
    lo = [x for x in z_poly_list if x[0] < cut_z - 1e-6]
    hi = [x for x in z_poly_list if x[0] > cut_z + 1e-6]
    at = [x for x in z_poly_list if abs(x[0] - cut_z) <= 1e-6]
    if at:
        p_cut = at[0][1]
    elif lo and hi:
        p_cut = lo[-1][1] if abs(cut_z - lo[-1][0]) <= abs(hi[0][0] - cut_z) else hi[0][1]
    else:
        return z_poly_list, []
    part_lo = lo + [(float(cut_z), p_cut)] if lo else []
    part_hi = [(float(cut_z), p_cut)] + hi if hi else []
    return part_lo, part_hi


def split_formwork_from_layers(
    z_poly_list,
    cut_x=None,
    cut_y=None,
    cut_z=None,
    solid_fill: bool = True,
    shell_thickness_mm: float = 15.0,
    include_bottom: bool = True,
    include_top: bool = True,
    n_samples: int = 256,
):
    from shapely.geometry import box as shapely_box
    if not z_poly_list or len(z_poly_list) < 2:
        return []

    BIG = 1e6
    xy_groups = [("", z_poly_list)]
    for axis_name, cut_val in [("X", cut_x), ("Y", cut_y)]:
        if cut_val is None:
            continue
        c = float(cut_val)
        next_groups = []
        for lbl, zp_list in xy_groups:
            if axis_name == "X":
                b_l = shapely_box(-BIG, -BIG, c, BIG)
                b_h = shapely_box(c, -BIG, BIG, BIG)
            else:
                b_l = shapely_box(-BIG, -BIG, BIG, c)
                b_h = shapely_box(-BIG, c, BIG, BIG)
            for tag_idx, clip_box in [("1", b_l), ("2", b_h)]:
                clipped = []
                for z_val, poly in zp_list:
                    cp = _largest_polygon(poly.intersection(clip_box))
                    if cp is not None:
                        clipped.append((z_val, cp))
                if len(clipped) >= 2:
                    tag = f"{axis_name}{tag_idx}"
                    next_groups.append((f"{lbl}_{tag}" if lbl else tag, clipped))
        xy_groups = next_groups

    z_groups = []
    for lbl, zp_list in xy_groups:
        if cut_z is not None:
            lo, hi = _split_z_polys_at_z(zp_list, float(cut_z))
            if len(lo) >= 2:
                z_groups.append((f"{lbl}_Z1" if lbl else "Z1", lo))
            if len(hi) >= 2:
                z_groups.append((f"{lbl}_Z2" if lbl else "Z2", hi))
        else:
            z_groups.append((lbl if lbl else "ALL", zp_list))

    final_parts = []
    for lbl, zp_list in z_groups:
        m = _build_loft_mesh_from_polys(
            zp_list,
            n_samples=n_samples,
            solid_fill=bool(solid_fill),
            shell_thickness_mm=float(shell_thickness_mm),
            include_bottom=bool(include_bottom),
            include_top=bool(include_top),
        )
        if m is not None and len(m.faces) > 0:
            final_parts.append((lbl, m))
    return final_parts


def generate_inner_formwork_from_paths(
    paths_items,
    inset_mm: float = 15.0,
    n_samples: int = 256,
    bottom_extra_mm: float = 0.0,
    top_extra_mm: float = 0.0,
    solid_fill: bool = True,
    shell_thickness_mm: float = 15.0,
    corner_round_mm: float = 0.0,
    include_bottom: bool = True,
    include_top: bool = True,
):
    if not paths_items:
        raise ValueError("먼저 슬라이싱을 실행해 TCP 경로를 생성해 주세요.")

    layer_polys = []
    for item in paths_items:
        if not item or len(item) < 3:
            continue
        poly_pts, _, is_travel = item[0], item[1], item[2]
        if is_travel or poly_pts is None or len(poly_pts) < 4:
            continue
        arr = np.asarray(poly_pts, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            continue
        z_val = float(np.mean(arr[:, 2]))
        xy = arr[:, :2]
        if np.linalg.norm(xy[0] - xy[-1]) > 1e-6:
            xy = np.vstack([xy, xy[0]])
        try:
            p = Polygon(xy)
            if not p.is_valid:
                p = p.buffer(0)
            p = _largest_polygon(p)
            if p is None:
                continue
        except Exception:
            continue
        if layer_polys and abs(layer_polys[-1][0] - z_val) < 1e-3:
            if p.area > layer_polys[-1][1].area:
                layer_polys[-1] = (z_val, p)
        else:
            layer_polys.append((z_val, p))

    if len(layer_polys) < 2:
        raise ValueError("3D 내부 거푸집을 생성하려면 최소 2개 이상의 닫힌 슬라이싱 레이어가 필요합니다.")
    layer_polys.sort(key=lambda x: x[0])

    z_poly_list = []
    d_in = max(float(inset_mm), 0.0)
    for z_val, poly in layer_polys:
        p_in = poly.buffer(-d_in, join_style=1) if d_in > 1e-6 else poly
        p_in = _largest_polygon(p_in)
        if p_in is None:
            continue
        p_in = _round_polygon_corners(p_in, corner_round_mm)
        z_poly_list.append((float(z_val), p_in))

    if len(z_poly_list) < 2:
        raise ValueError(f"안쪽 오프셋({d_in:.1f}mm) 결과 유효한 단면이 부족합니다. 값을 줄여 주세요.")

    if float(bottom_extra_mm) > 1e-6:
        z0, p0 = z_poly_list[0]
        z_poly_list.insert(0, (z0 - float(bottom_extra_mm), p0))
    if float(top_extra_mm) > 1e-6:
        zt, pt = z_poly_list[-1]
        z_poly_list.append((zt + float(top_extra_mm), pt))

    final_mesh = _build_loft_mesh_from_polys(
        z_poly_list,
        n_samples=n_samples,
        solid_fill=bool(solid_fill),
        shell_thickness_mm=float(shell_thickness_mm),
        include_bottom=bool(include_bottom),
        include_top=bool(include_top),
    )
    if final_mesh is None:
        raise ValueError("거푸집 메시 생성에 실패했습니다.")
    return final_mesh, z_poly_list


def build_formwork_preview_fig(buf, fw_mesh, opacity=0.55, show_model=False, model_mesh=None,
                               split_parts=None, explode_mm=0.0, cut_planes=None, show_offsets=False, height=820):
    fig = go.Figure()
    center_color = PATH_COLOR_LIGHT if show_offsets else PATH_COLOR_DEFAULT
    if buf and len(buf.get("solid", {}).get("x", [])) > 0:
        fig.add_trace(go.Scatter3d(x=buf["solid"]["x"], y=buf["solid"]["y"], z=buf["solid"]["z"],
                                   mode="lines", line=dict(width=4, color=center_color), name="슬라이싱 경로 (TCP)", showlegend=True))
    if buf and len(buf.get("dot", {}).get("x", [])) > 0:
        fig.add_trace(go.Scatter3d(x=buf["dot"]["x"], y=buf["dot"]["y"], z=buf["dot"]["z"],
                                   mode="lines", line=dict(width=3, dash="dot", color="#FF0000"), name="비출력 이동", showlegend=True))
    if show_offsets and buf:
        for key, nm, sl in [("off_l", "레이어 폭 (좌)", True), ("off_r", "레이어 폭 (우)", False)]:
            if len(buf.get(key, {}).get("x", [])) > 0:
                fig.add_trace(go.Scatter3d(x=buf[key]["x"], y=buf[key]["y"], z=buf[key]["z"],
                                           mode="lines", line=dict(width=4, color=OFFSET_DARK_GRAY), name=nm, showlegend=sl))
        if len(buf.get("caps", {}).get("x", [])) > 0:
            fig.add_trace(go.Scatter3d(x=buf["caps"]["x"], y=buf["caps"]["y"], z=buf["caps"]["z"],
                                       mode="lines", line=dict(width=6, color=CAP_COLOR), name="캡 강조", showlegend=False))
    if show_model and model_mesh is not None and len(model_mesh.faces) > 0:
        mv, mf = model_mesh.vertices, model_mesh.faces
        fig.add_trace(go.Mesh3d(x=mv[:, 0], y=mv[:, 1], z=mv[:, 2], i=mf[:, 0], j=mf[:, 1], k=mf[:, 2],
                                color="#94A3B8", opacity=0.25, flatshading=True, name="원본 모델", showlegend=True, hoverinfo="skip"))
    palette = ["#D97706", "#2563EB", "#16A34A", "#DC2626", "#9333EA", "#0891B2", "#CA8A04", "#DB2777"]
    light = dict(ambient=0.6, diffuse=0.85, roughness=0.85, specular=0.15)
    if split_parts:
        all_c = np.asarray(fw_mesh.bounding_box.centroid, dtype=float) if fw_mesh is not None else np.zeros(3)
        for idx, (lbl, pm) in enumerate(split_parts):
            if pm is None or len(pm.faces) == 0:
                continue
            pv = np.asarray(pm.vertices, dtype=float).copy()
            if float(explode_mm) > 0.0 and len(split_parts) > 1:
                pv = pv + np.sign(np.asarray(pm.bounding_box.centroid, dtype=float) - all_c) * float(explode_mm)
            pf = pm.faces
            fig.add_trace(go.Mesh3d(x=pv[:, 0], y=pv[:, 1], z=pv[:, 2], i=pf[:, 0], j=pf[:, 1], k=pf[:, 2],
                                    color=palette[idx % len(palette)], opacity=float(opacity), flatshading=True,
                                    lighting=light, name=f"분할 {idx + 1} ({lbl})", showlegend=True))
    elif fw_mesh is not None and len(fw_mesh.faces) > 0:
        fv, ff = fw_mesh.vertices, fw_mesh.faces
        fig.add_trace(go.Mesh3d(x=fv[:, 0], y=fv[:, 1], z=fv[:, 2], i=ff[:, 0], j=ff[:, 1], k=ff[:, 2],
                                color="#D97706", opacity=float(opacity), flatshading=True, lighting=light,
                                name="내부 거푸집 STL", showlegend=True))
    if cut_planes and fw_mesh is not None and len(fw_mesh.faces) > 0:
        b = np.asarray(fw_mesh.bounds, dtype=float)
        pad = 15.0
        x0, x1, y0, y1, z0, z1 = b[0, 0] - pad, b[1, 0] + pad, b[0, 1] - pad, b[1, 1] + pad, b[0, 2] - pad, b[1, 2] + pad
        if cut_planes.get("x") is not None:
            c = float(cut_planes["x"])
            fig.add_trace(go.Mesh3d(x=[c]*4, y=[y0, y1, y1, y0], z=[z0, z0, z1, z1], i=[0, 0], j=[1, 2], k=[2, 3],
                                    color="#EF4444", opacity=0.22, name=f"X 절단면 ({c:.1f}mm)", showlegend=True, hoverinfo="skip"))
        if cut_planes.get("y") is not None:
            c = float(cut_planes["y"])
            fig.add_trace(go.Mesh3d(x=[x0, x1, x1, x0], y=[c]*4, z=[z0, z0, z1, z1], i=[0, 0], j=[1, 2], k=[2, 3],
                                    color="#10B981", opacity=0.22, name=f"Y 절단면 ({c:.1f}mm)", showlegend=True, hoverinfo="skip"))
        if cut_planes.get("z") is not None:
            c = float(cut_planes["z"])
            fig.add_trace(go.Mesh3d(x=[x0, x1, x1, x0], y=[y0, y0, y1, y1], z=[c]*4, i=[0, 0], j=[1, 2], k=[2, 3],
                                    color="#3B82F6", opacity=0.22, name=f"Z 절단면 ({c:.1f}mm)", showlegend=True, hoverinfo="skip"))
    fig.update_layout(scene=dict(aspectmode="data", camera=dict(projection=dict(type="orthographic"))),
                      height=height, margin=dict(l=0, r=0, t=10, b=0), uirevision="keep_formwork_preview",
                      legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01))
    return fig

if "ui_banner" not in st.session_state:
    st.session_state.ui_banner = None

if "main_view" not in st.session_state:
    st.session_state.main_view = "슬라이싱 경로 (3D)"

if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None

for _fw_k, _fw_v in {
    "formwork_mesh_raw": None, "formwork_z_polys_raw": None,
    "formwork_stl_name": None,
    "formwork_dx": 0.0, "formwork_dy": 0.0, "formwork_dz": 0.0, "formwork_rz": 0.0,
    "formwork_opacity": 0.65, "formwork_show_model": False,
    "fw_solid_fill": True, "fw_shell_thickness_mm": 15.0, "fw_corner_round_mm": 0.0,
    "fw_include_bottom": True, "fw_include_top": True,
    "fw_split_enable_x": False, "fw_split_enable_y": False, "fw_split_enable_z": False,
    "fw_split_val_x": None, "fw_split_val_y": None, "fw_split_val_z": None,
    "fw_split_explode_mm": 15.0, "fw_split_show_planes": True,
}.items():
    if _fw_k not in st.session_state:
        st.session_state[_fw_k] = _fw_v

if "ext_const_enable_a1" not in st.session_state:
    st.session_state.ext_const_enable_a1 = False
if "ext_const_enable_a2" not in st.session_state:
    st.session_state.ext_const_enable_a2 = False
if "ext_use_a3" not in st.session_state:
    st.session_state.ext_use_a3 = False
if "ext_use_a4" not in st.session_state:
    st.session_state.ext_use_a4 = False

if "ext_const_xmin" not in st.session_state:
    st.session_state.ext_const_xmin = 0.0
if "ext_const_xmax" not in st.session_state:
    st.session_state.ext_const_xmax = 6000.0
if "ext_const_a1_at_xmin" not in st.session_state:
    st.session_state.ext_const_a1_at_xmin = 4000.0
if "ext_const_a1_at_xmax" not in st.session_state:
    st.session_state.ext_const_a1_at_xmax = 0.0

if "ext_const_ymin" not in st.session_state:
    st.session_state.ext_const_ymin = 0.0
if "ext_const_ymax" not in st.session_state:
    st.session_state.ext_const_ymax = 1000.0
if "ext_const_a2_at_ymin" not in st.session_state:
    st.session_state.ext_const_a2_at_ymin = 500.0
if "ext_const_a2_at_ymax" not in st.session_state:
    st.session_state.ext_const_a2_at_ymax = 0.0

if "ext_const_speed_mm_s" not in st.session_state:
    st.session_state.ext_const_speed_mm_s = 200.0
if "ext_const_eps_mm" not in st.session_state:
    st.session_state.ext_const_eps_mm = 0.5
if "thin_wall_centerline_threshold_mm" not in st.session_state:
    st.session_state.thin_wall_centerline_threshold_mm = 0.1
if "ext_const_apply_print_only" not in st.session_state:
    st.session_state.ext_const_apply_print_only = False
if "ext_const_travel_interp" not in st.session_state:
    st.session_state.ext_const_travel_interp = True
if "extconsta2usestep" not in st.session_state:
    st.session_state.extconsta2usestep = False
if "extconsta2stepmm" not in st.session_state:
    st.session_state.extconsta2stepmm = 60.0
if "singularity_avoid_enable" not in st.session_state:
    st.session_state.singularity_avoid_enable = False
if "singularity_z_trigger" not in st.session_state:
    st.session_state.singularity_z_trigger = 0.0
if "singularity_lift_z" not in st.session_state:
    st.session_state.singularity_lift_z = 300.0
if "stl_cur_dim_x" not in st.session_state:
    st.session_state.stl_cur_dim_x = 0.0
if "stl_cur_dim_y" not in st.session_state:
    st.session_state.stl_cur_dim_y = 0.0
if "stl_cur_dim_z" not in st.session_state:
    st.session_state.stl_cur_dim_z = 0.0
if "stl_target_dim_x" not in st.session_state:
    st.session_state.stl_target_dim_x = 0.0
if "stl_target_dim_y" not in st.session_state:
    st.session_state.stl_target_dim_y = 0.0
if "stl_target_dim_z" not in st.session_state:
    st.session_state.stl_target_dim_z = 0.0
if "stl_apply_dims" not in st.session_state:
    st.session_state.stl_apply_dims = False
if "stl_lock_ratio" not in st.session_state:
    st.session_state.stl_lock_ratio = False
if "use_point_range" not in st.session_state:
    st.session_state.use_point_range = False
if "custom_pt_start" not in st.session_state:
    st.session_state.custom_pt_start = 1
if "custom_pt_end" not in st.session_state:
    st.session_state.custom_pt_end = 64000
if "rapid_use_custom_endpoints" not in st.session_state:
    st.session_state.rapid_use_custom_endpoints = False
if "rapid_endpoints_auto_ext" not in st.session_state:
    st.session_state.rapid_endpoints_auto_ext = True
if "rapid_start_x" not in st.session_state: st.session_state.rapid_start_x = 0.0
if "rapid_start_y" not in st.session_state: st.session_state.rapid_start_y = 0.0
if "rapid_start_z" not in st.session_state: st.session_state.rapid_start_z = 200.0
if "rapid_start_a1" not in st.session_state: st.session_state.rapid_start_a1 = 0.0
if "rapid_start_a2" not in st.session_state: st.session_state.rapid_start_a2 = 0.0
if "rapid_start_a3" not in st.session_state: st.session_state.rapid_start_a3 = 0.0
if "rapid_start_a4" not in st.session_state: st.session_state.rapid_start_a4 = 0.0
if "rapid_end_x" not in st.session_state: st.session_state.rapid_end_x = 0.0
if "rapid_end_y" not in st.session_state: st.session_state.rapid_end_y = 0.0
if "rapid_end_z" not in st.session_state: st.session_state.rapid_end_z = 200.0
if "rapid_end_a1" not in st.session_state: st.session_state.rapid_end_a1 = 0.0
if "rapid_end_a2" not in st.session_state: st.session_state.rapid_end_a2 = 0.0
if "rapid_end_a3" not in st.session_state: st.session_state.rapid_end_a3 = 0.0
if "rapid_end_a4" not in st.session_state: st.session_state.rapid_end_a4 = 0.0
ensure_anim_buffers()

# =========================
# 접근 권한
# =========================
ALLOWED_WITH_EXPIRY = {"wnckddn!@": None, "kaist_aramco3D": "2026-12-31", "kmou*": "2026-12-31", "DY25-01D4-E5F6-G7H8-I9J0-K1L2": "2030-12-30"}
def check_key_valid(k: str):
    if not k or k not in ALLOWED_WITH_EXPIRY:
        return False, None, None, "유효하지 않은 키입니다."
    exp = ALLOWED_WITH_EXPIRY[k]
    if exp is None:
        return True, None, None, "만료일 없음"
    try:
        exp_date = date.fromisoformat(exp)
    except Exception:
        return False, None, None, "키 만료일 형식 오류(YYYY-MM-DD)."
    today = date.today()
    remaining = (exp_date - today).days
    if remaining < 0:
        return False, exp_date, remaining, f"만료일 경과: {exp_date.isoformat()}"
    elif remaining == 0:
        return True, exp_date, remaining, f"오늘 만료 ({exp_date.isoformat()})"
    else:
        return True, exp_date, remaining, f"만료일: {exp_date.isoformat()} · {remaining}일 남음"

KEY_OK, EXP_DATE, REMAINING, STATUS_TXT = check_key_valid(st.session_state.get("access_key", ""))
uploaded = st.sidebar.file_uploader("STL 업로드", type=["stl"], help="최대 업로드 용량: 200MB")
if uploaded is not None:
    is_new_upload = (st.session_state.get("last_uploaded_name") != getattr(uploaded, "name", None))
    if is_new_upload:
        st.session_state["raw_stl_bytes"] = uploaded.read()
        st.session_state["selected_mesh_idx"] = 0
        st.session_state["stl_cur_dim_x"] = 0.0
        st.session_state["stl_cur_dim_y"] = 0.0
        st.session_state["stl_cur_dim_z"] = 0.0
    elif "raw_stl_bytes" not in st.session_state:
        st.session_state["raw_stl_bytes"] = uploaded.read()

    # 캐시 또는 세션에서 raw_submeshes_cache 불러오기
    if is_new_upload or "stl_discrete_objects" not in st.session_state:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp:
            tmp.write(st.session_state["raw_stl_bytes"])
            tmp_path = tmp.name

        loaded_geom = trimesh.load(tmp_path)
        raw_submeshes = []
        if isinstance(loaded_geom, trimesh.Scene):
            for g in loaded_geom.geometry.values():
                if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                    raw_submeshes.append(g)
        elif isinstance(loaded_geom, trimesh.Trimesh):
            raw_submeshes.append(loaded_geom)
        else:
            st.error("지원하지 않는 3D 모델 형식입니다.")
            st.stop()

        # 정점 병합 및 메시 클리닝 (떨어진 미세 틈새/경계 정점 합치기)
        cleaned_submeshes = []
        for m in raw_submeshes:
            mc = m.copy()
            try:
                mc.merge_vertices(merge_tex=True, merge_norm=True)
                mc.remove_duplicate_faces()
                mc.remove_degenerate_faces()
            except Exception:
                pass
            cleaned_submeshes.append(mc)

        # 연결된 컴포넌트 단위로 분할
        discrete_candidates = []
        for m in cleaned_submeshes:
            split_parts = m.split(only_watertight=False)
            if isinstance(split_parts, (list, np.ndarray)) and len(split_parts) > 0:
                discrete_candidates.extend([p for p in split_parts if len(p.faces) > 0])
            else:
                discrete_candidates.append(m)

        # 1~2개 미세 면, 노이즈 파편 필터링 (최소 면 8개 이상)
        valid_parts = [p for p in discrete_candidates if len(p.faces) >= 8]
        if not valid_parts:
            valid_parts = discrete_candidates

        # AABB(바운딩 박스) 접촉/중첩 판정을 통한 '통으로 간주' 그룹화
        def do_boxes_touch_or_intersect(b1, b2, tol=0.5):
            return not (b1[1][0] < b2[0][0] - tol or b1[0][0] > b2[1][0] + tol or
                        b1[1][1] < b2[0][1] - tol or b1[0][1] > b2[1][1] + tol or
                        b1[1][2] < b2[0][2] - tol or b1[0][2] > b2[1][2] + tol)

        num_parts = len(valid_parts)
        adj = [[] for _ in range(num_parts)]
        for i in range(num_parts):
            b1 = valid_parts[i].bounds
            for j in range(i + 1, num_parts):
                b2 = valid_parts[j].bounds
                if do_boxes_touch_or_intersect(b1, b2, tol=0.5):
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * num_parts
        discrete_objects = []
        for i in range(num_parts):
            if visited[i]:
                continue
            group = []
            queue = [i]
            visited[i] = True
            while queue:
                curr = queue.pop(0)
                group.append(valid_parts[curr])
                for neighbor in adj[curr]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            if len(group) == 1:
                discrete_objects.append(group[0])
            else:
                try:
                    discrete_objects.append(trimesh.util.concatenate(group))
                except Exception:
                    discrete_objects.extend(group)

        if not discrete_objects:
            st.error("유효한 메시 형상을 추출할 수 없습니다.")
            st.stop()

        discrete_objects.sort(key=lambda o: len(o.faces), reverse=True)
        st.session_state["stl_discrete_objects"] = discrete_objects

    discrete_objects = st.session_state.get("stl_discrete_objects", [])

    # STL 업로드 바로 아래에 객체 선택 UI 배치
    if len(discrete_objects) > 1:
        options = ["전체 객체 (통합)"] + [
            f"객체 {i+1} (면: {len(obj.faces)}개, W:{obj.extents[0]:.1f} H:{obj.extents[1]:.1f} Z:{obj.extents[2]:.1f})"
            for i, obj in enumerate(discrete_objects)
        ]
        curr_choice = int(st.session_state.get("selected_mesh_idx", 0))
        if curr_choice >= len(options):
            curr_choice = 0

        selected_label = st.sidebar.selectbox(
            f"📦 STL 객체 선택 (총 {len(discrete_objects)}개 분리 객체)",
            options=options,
            index=curr_choice,
            key="mesh_select_box"
        )
        selected_idx = options.index(selected_label)
        if selected_idx != st.session_state.get("selected_mesh_idx", 0):
            st.session_state["selected_mesh_idx"] = selected_idx
            st.session_state["stl_cur_dim_x"] = 0.0  # 객체 변경 시 치수 재계산 유도
            st.rerun()
with st.sidebar.expander("STL 치수(X, Y, Z 크기) 수정", expanded=False):
    cur_dx = float(st.session_state.get("stl_cur_dim_x", 0.0))
    cur_dy = float(st.session_state.get("stl_cur_dim_y", 0.0))
    cur_dz = float(st.session_state.get("stl_cur_dim_z", 0.0))
    if cur_dx > 0 or cur_dy > 0 or cur_dz > 0:
        st.markdown(f"**현재 치수(mm):** `X: {cur_dx:.2f}` × `Y: {cur_dy:.2f}` × `Z: {cur_dz:.2f}`")
    else:
        st.caption("STL 업로드 시 현재 치수(mm)가 자동 표시됩니다.")

    dim_x = st.number_input("수정 X 치수 (mm)", value=float(st.session_state.get("stl_target_dim_x", cur_dx if cur_dx > 0 else 100.0)), step=10.0, format="%.2f", key="input_dim_x")
    dim_y = st.number_input("수정 Y 치수 (mm)", value=float(st.session_state.get("stl_target_dim_y", cur_dy if cur_dy > 0 else 100.0)), step=10.0, format="%.2f", key="input_dim_y")
    dim_z = st.number_input("수정 Z 치수 (mm)", value=float(st.session_state.get("stl_target_dim_z", cur_dz if cur_dz > 0 else 50.0)), step=10.0, format="%.2f", key="input_dim_z")
    lock_ratio = st.checkbox("비율 고정 (X 변경 시 Y, Z 동일 비율 변경)", value=bool(st.session_state.get("stl_lock_ratio", False)), key="stl_lock_ratio")

    if st.button("치수 적용", use_container_width=True, key="apply_stl_dims"):
        st.session_state["stl_target_dim_x"] = float(dim_x)
        st.session_state["stl_target_dim_y"] = float(dim_y)
        st.session_state["stl_target_dim_z"] = float(dim_z)
        st.session_state["stl_apply_dims"] = True
        st.sidebar.success("STL 치수(크기)를 적용했습니다.")
        st.rerun()

def _stl_auto_positive_position():
    current = st.session_state.get("mesh")
    if current is None or len(current.vertices) == 0:
        st.session_state["stl_auto_message"] = "먼저 STL을 업로드하고 회전을 적용하세요."
        return
    bounds = np.asarray(current.bounds, dtype=float)
    if not np.isfinite(bounds).all():
        st.session_state["stl_auto_message"] = "유효한 모델 좌표가 없습니다."
        return
    delta = -bounds[0]
    for axis, amount in zip("xyz", delta):
        old = float(st.session_state.get("stl_move_" + axis, 0.0)) if st.session_state.get("stl_apply_move", False) else 0.0
        total = old + float(amount)
        if abs(total) < 1e-10:
            total = 0.0
        st.session_state["stl_move_" + axis] = total
        st.session_state["ui_stl_move_" + axis] = total
    st.session_state["stl_apply_move"] = True
    st.session_state["main_view"] = "STL 미리보기"
    st.session_state["stl_auto_message"] = "자동이동 적용: X/Y/Z 최소좌표를 각각 0으로 정렬했습니다."


with st.sidebar.expander("STL 위치/회전 보정 · 자동이동 · STL 저장", expanded=True):
    for axis in "xyz":
        if "ui_stl_move_" + axis not in st.session_state:
            st.session_state["ui_stl_move_" + axis] = float(st.session_state.get("stl_move_" + axis, 0.0))
    move_x = st.number_input("이동 X(mm)", step=10.0, format="%.6f", key="ui_stl_move_x")
    move_y = st.number_input("이동 Y(mm)", step=10.0, format="%.6f", key="ui_stl_move_y")
    move_z = st.number_input("이동 Z(mm)", step=10.0, format="%.6f", key="ui_stl_move_z")
    if st.button("이동 적용", use_container_width=True, key="apply_stl_move"):
        for axis, value in zip("xyz", (move_x, move_y, move_z)):
            st.session_state["stl_move_" + axis] = float(value)
        st.session_state["stl_apply_move"] = True
        st.session_state["main_view"] = "STL 미리보기"

    rot_x = st.number_input("회전 Rx(deg)", value=float(st.session_state.get("stl_rot_x", 0.0)), step=1.0, format="%.3f")
    rot_y = st.number_input("회전 Ry(deg)", value=float(st.session_state.get("stl_rot_y", 0.0)), step=1.0, format="%.3f")
    rot_z = st.number_input("회전 Rz(deg)", value=float(st.session_state.get("stl_rot_z", 0.0)), step=1.0, format="%.3f")
    if st.button("회전 적용", use_container_width=True, key="apply_stl_rot"):
        for axis, value in zip("xyz", (rot_x, rot_y, rot_z)):
            st.session_state["stl_rot_" + axis] = float(value)
        st.session_state["stl_apply_rot"] = True
        st.session_state["main_view"] = "STL 미리보기"
    st.button("자동이동 (X/Y/Z 최소좌표 → 0)", on_click=_stl_auto_positive_position,
              use_container_width=True, key="auto_positive_stl", disabled=(uploaded is None))
    st.caption("회전 적용 후 자동이동을 누르세요. 이동 X/Y/Z에는 원래 위치 기준 총 이동량이 표시됩니다. 모델 좌표는 0 이상으로 정렬되지만 이동량 자체는 음수일 수 있습니다.")
    if st.session_state.get("stl_auto_message"):
        st.info(st.session_state.pop("stl_auto_message"))
    stl_save_slot = st.container()


# =========================
# 파라미터
# =========================
st.sidebar.header("기본 파라미터")
z_int = st.sidebar.number_input("레이어(Z) 간격 (mm)", 1.0, 1000.0, 15.0)
feed_mm_s = st.sidebar.number_input("이송속도 (mm/s)", 1, 500, 200)
feed = feed_mm_s * 60
ref_x = st.sidebar.number_input("시작기준좌표(X)", value=0.0)
ref_y = st.sidebar.number_input("시작기준좌표(Y)", value=0.0)
thin_wall_centerline_threshold_mm = st.sidebar.number_input("센터라인 변환 두께 이하 (mm)", min_value=0.0, max_value=1000.0, value=float(st.session_state.thin_wall_centerline_threshold_mm), step=0.01, format="%.2f", key="ui_thin_wall_threshold")
st.session_state.thin_wall_centerline_threshold_mm = float(thin_wall_centerline_threshold_mm)
st.session_state.thin_wall_centerline_threshold_mm = float(thin_wall_centerline_threshold_mm)

# [수정] 시작기준좌표 하단에 '시작점 고정' 옵션 배치
fix_start = st.sidebar.checkbox("시작점 고정", value=False)
# [수정] 자동 연결 UI는 제거하고, 시작점 고정 여부에 따라 내부적으로 자동 전환되도록 설정
actual_auto_start = not fix_start

st.sidebar.subheader("압출 옵션")
e_on = st.sidebar.checkbox("재료토출(E) 삽입")
start_e_on = st.sidebar.checkbox("연속 레이어 출력", value=False, disabled=not e_on)
start_e_val = st.sidebar.number_input("시작 E 값", value=0.1, disabled=not (e_on and start_e_on))


st.sidebar.subheader("경로처리")
seq_print = st.sidebar.checkbox("순차 출력 (1개씩)", value=False)
seq_group_inner = st.sidebar.checkbox("내부 폐구간 그룹화", value=True, disabled=not seq_print)


with st.sidebar.expander("코너 라운딩(R) 옵션", expanded=False):
    enable_fillet = st.checkbox("라운딩 적용", value=False, key="enable_fillet")
    fillet_r = st.number_input("R 반경 (mm)", min_value=0.0, max_value=1000.0, value=20.0, step=1.0, key="fillet_r", disabled=not enable_fillet)

trim_dist = st.sidebar.number_input("트림 거리(mm)", 0.0, 1000.0, 50.0)
min_spacing = st.sidebar.number_input("최소 점간격(mm)", 0.0, 1000.0, 5.0)
with st.sidebar.expander("노즐 직경/오프셋 옵션", expanded=False):
    nozzle_diameter = st.number_input("노즐 직경(mm)", min_value=0.0, max_value=1000.0, value=float(st.session_state.get("nozzle_diameter_mm", 0.0)), step=0.5, help="입력한 노즐 직경의 반지름(직경/2)만큼 안쪽으로 오프셋합니다.")
    st.session_state["nozzle_diameter_mm"] = float(nozzle_diameter)
    enable_inward_offset = st.checkbox("노즐 반지름만큼 안쪽 오프셋 출력", value=bool(st.session_state.get("enable_inward_offset", False)))
    st.session_state["enable_inward_offset"] = bool(enable_inward_offset)
    skip_invalid_offset = st.checkbox("역오프셋/소멸 구간은 출력하지 않고 종료", value=bool(st.session_state.get("skip_invalid_offset", True)))
    st.session_state["skip_invalid_offset"] = bool(skip_invalid_offset)

with st.sidebar.expander("바닥면 채움 옵션 (연속 면 채움)", expanded=False):
    enable_solid_infill = st.checkbox(
        "바닥면 채움 활성화 (외곽선+지그재그 / 교차)",
        value=bool(st.session_state.get("enable_solid_infill", False)),
        help="노즐 직경(미입력 시 트림 거리) 간격 또는 지정 줄 수로 내부를 연속 채움합니다.",
        key="ui_enable_solid_infill",
    )
    st.session_state["enable_solid_infill"] = bool(enable_solid_infill)
    _infill_dir_opts = ["X축 왕복", "Y축 왕복", "X/Y 교차 (지그재그)"]
    _infill_dir_map = {"X축 왕복": "X", "Y축 왕복": "Y", "X/Y 교차 (지그재그)": "XY"}
    _infill_rev_map = {v: k for k, v in _infill_dir_map.items()}
    _cur_dir_lbl = _infill_rev_map.get(st.session_state.get("solid_infill_dir", "X"), "X축 왕복")
    _sel_dir_lbl = st.selectbox(
        "지그재그 채움 방향",
        options=_infill_dir_opts,
        index=_infill_dir_opts.index(_cur_dir_lbl),
        disabled=(not enable_solid_infill),
        help="X/Y 교차 선택 시 외곽선 루프 없이 1층 X축 왕복, 2층 Y축 왕복으로 교차 적층합니다.",
        key="ui_solid_infill_dir",
    )
    st.session_state["solid_infill_dir"] = _infill_dir_map[_sel_dir_lbl]
    _infill_line_cnt = st.number_input(
        "채움 줄 수 (0 = 자동)",
        min_value=0,
        max_value=500,
        value=int(st.session_state.get("solid_infill_line_count", 0)),
        step=1,
        disabled=(not enable_solid_infill),
        help="0이면 노즐 직경(미입력 시 트림 거리) 기준으로 자동 계산합니다. 2 이상 입력 시 해당 줄 수로 균등 분할합니다.",
        key="ui_solid_infill_line_count",
    )
    st.session_state["solid_infill_line_count"] = int(_infill_line_cnt)

# [수정] 기존 UI에 있던 auto_start 체크박스 삭제 완료
m30_on = st.sidebar.checkbox("M30 추가", value=False)

slice_clicked = st.sidebar.button("모델 슬라이싱", use_container_width=True)
access_key = st.sidebar.text_input("라이선스키", type="password", key="access_key", help="라이선스키를 입력하면 코드생성 및 부가기능이 활성화됩니다.")
if st.session_state.get("access_key", ""):
    if KEY_OK:
        if EXP_DATE is None:
            st.sidebar.success(STATUS_TXT)
        else:
            d_mark = f"D-{REMAINING}" if REMAINING > 0 else "D-DAY"
            st.sidebar.info(f"{STATUS_TXT} ({d_mark})")
    else:
        st.sidebar.error(STATUS_TXT)
else:
    st.sidebar.info("CODE를 생성하시려면 라이선스키를 입력하세요.")

current_key = st.session_state.get("access_key", "")
can_download_log = (current_key == "wnckddn!@")
if can_download_log:
    log_paths = ["/var/data/access_log.csv", "./data/access_log.csv"]
    found_log = next((lp for lp in log_paths if Path(lp).exists()), None)
    if found_log is None:
        found_log = log_paths[0]
        try:
            Path(found_log).parent.mkdir(parents=True, exist_ok=True)
            if not Path(found_log).exists():
                Path(found_log).write_text("Timestamp,IP,Country,Region,City,Timezone,ISP,X-Forwarded-For,X-Real-Ip,Host,User-Agent,Referer,Origin,Accept-Language\n", encoding="utf-8")
        except Exception:
            pass
    try:
        log_bytes = Path(found_log).read_bytes()
        st.sidebar.download_button(
            label="CSV 다운로드",
            data=log_bytes,
            file_name="access_log.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_access_log_csv_direct",
        )
    except Exception as e:
        st.sidebar.error(f"CSV 읽기 실패: {e}")

with st.sidebar.expander("G-code 포인트(좌표) 범위 지정", expanded=False):
    use_point_range = st.checkbox("포인트 범위 직접 지정", value=bool(st.session_state.get("use_point_range", False)), key="use_point_range")
    col_pt1, col_pt2 = st.columns(2)
    pt_start_num = col_pt1.number_input("시작 번호", min_value=1, max_value=100000, value=int(st.session_state.get("custom_pt_start", 1)), step=1, disabled=not use_point_range, key="custom_pt_start")
    default_end_val = 63998 if st.session_state.get("rapid_use_custom_endpoints", False) else 64000
    pt_end_num = col_pt2.number_input("끝 번호", min_value=1, max_value=100000, value=int(st.session_state.get("custom_pt_end", default_end_val)), step=1, disabled=not use_point_range, key="custom_pt_end")



if uploaded is not None:
    is_new_upload = (st.session_state.get("last_uploaded_name") != getattr(uploaded, "name", None))
    discrete_objects = st.session_state.get("stl_discrete_objects", [])
    selected_idx = int(st.session_state.get("selected_mesh_idx", 0))
    if len(discrete_objects) > 1:
        if selected_idx == 0:
            mesh = trimesh.util.concatenate(discrete_objects)
        elif selected_idx - 1 < len(discrete_objects):
            mesh = discrete_objects[selected_idx - 1].copy()
        else:
            mesh = discrete_objects[0].copy()
    elif len(discrete_objects) == 1:
        mesh = discrete_objects[0].copy()
    else:
        st.error("유효한 메시 형상을 찾을 수 없습니다.")
        st.stop()
    extents = np.asarray(mesh.extents, dtype=float)
    max_extent = float(np.max(extents)) if extents.size else 0.0
    scale_to_mm = 1000.0 if (0.0 < max_extent <= 20.0) else 1.0
    if scale_to_mm != 1.0:
        mesh.apply_scale(scale_to_mm)
        extents = np.asarray(mesh.extents, dtype=float)

    if is_new_upload or st.session_state.get("stl_cur_dim_x", 0.0) == 0.0:
        st.session_state["stl_cur_dim_x"] = float(extents[0]) if len(extents) > 0 else 0.0
        st.session_state["stl_cur_dim_y"] = float(extents[1]) if len(extents) > 1 else 0.0
        st.session_state["stl_cur_dim_z"] = float(extents[2]) if len(extents) > 2 else 0.0
        st.session_state["stl_target_dim_x"] = float(extents[0]) if len(extents) > 0 else 100.0
        st.session_state["stl_target_dim_y"] = float(extents[1]) if len(extents) > 1 else 100.0
        st.session_state["stl_target_dim_z"] = float(extents[2]) if len(extents) > 2 else 50.0
        st.session_state["stl_apply_dims"] = False

    if bool(st.session_state.get("stl_apply_dims", False)):
        t_x = float(st.session_state.get("stl_target_dim_x", extents[0]))
        t_y = float(st.session_state.get("stl_target_dim_y", extents[1]))
        t_z = float(st.session_state.get("stl_target_dim_z", extents[2]))
        if bool(st.session_state.get("stl_lock_ratio", False)) and extents[0] > 1e-6:
            r = t_x / extents[0]
            t_y = extents[1] * r
            t_z = extents[2] * r
            st.session_state["stl_target_dim_y"] = t_y
            st.session_state["stl_target_dim_z"] = t_z
        sx = t_x / extents[0] if extents[0] > 1e-6 else 1.0
        sy = t_y / extents[1] if extents[1] > 1e-6 else 1.0
        sz = t_z / extents[2] if extents[2] > 1e-6 else 1.0
        mesh.apply_scale([sx, sy, sz])
        extents = np.asarray(mesh.extents, dtype=float)
        st.session_state["stl_cur_dim_x"] = float(extents[0])
        st.session_state["stl_cur_dim_y"] = float(extents[1])
        st.session_state["stl_cur_dim_z"] = float(extents[2])

    scale_matrix = np.eye(4)
    scale_matrix[2, 2] = 1.0000001
    mesh.apply_transform(scale_matrix)

    if bool(st.session_state.get("stl_apply_move", False)):
        mesh = _apply_translation_to_mesh(
            mesh,
            dx=float(st.session_state.get("stl_move_x", 0.0)),
            dy=float(st.session_state.get("stl_move_y", 0.0)),
            dz=float(st.session_state.get("stl_move_z", 0.0)),
        )


    if bool(st.session_state.get("stl_apply_rot", False)):
        mesh = _apply_rotation_about_centroid(
            mesh,
            rz_deg=float(st.session_state.get("stl_rot_z", 0.0)),
            rx_deg=float(st.session_state.get("stl_rot_x", 0.0)),
            ry_deg=float(st.session_state.get("stl_rot_y", 0.0)),
        )

    # --- 자동 두께 조절 ---
    offset_val = float(st.session_state.get("applied_offset_val", 0.0))
    if offset_val != 0.0:
        try:
            bounds = mesh.bounds
            z_min = bounds[0][2]
            z_max = bounds[1][2]
            height = z_max - z_min
            sec = mesh.section(plane_origin=[0, 0, z_min + min(1.0, height/2.0)], plane_normal=[0, 0, 1])
            if sec is not None:
                slice2D, to3D = sec.to_2D()
                segments = []
                for seg in slice2D.discrete:
                    seg = np.array(seg)
                    seg3d = (to3D @ np.hstack([seg, np.zeros((len(seg), 1)), np.ones((len(seg), 1))]).T).T[:, :3]
                    segments.append(seg3d)

                polys = _build_polygons_from_segments(segments)
                extruded_meshes = []
                for poly in polys:
                    buffered = poly.buffer(offset_val / 2.0, join_style=2)
                    geoms = [buffered] if buffered.geom_type == 'Polygon' else list(buffered.geoms)
                    for g in geoms:
                        if g.geom_type == 'Polygon' and not g.is_empty:
                            ex_mesh = _extrude_robust_dense(g, height=height)
                            extruded_meshes.append(ex_mesh)
                if extruded_meshes:
                    import trimesh.util
                    mesh = trimesh.util.concatenate(extruded_meshes)
                    mesh.apply_translation([0, 0, z_min])
                else:
                    st.sidebar.error(f"조절량({offset_val}mm)이 원본 벽 두께보다 커서 형상이 소멸되었습니다.")
        except Exception:
            pass

    st.session_state.mesh = mesh

    with stl_save_slot:
        st.download_button(
            "현재 선택 객체 STL 저장",
            data=trimesh.exchange.stl.export_stl(mesh),
            file_name=f"{Path(getattr(uploaded, 'name', 'model.stl')).stem}_object{int(st.session_state.get('selected_mesh_idx', 0))}_transformed.stl",
            mime="model/stl", use_container_width=True, key="download_transformed_selected_stl")
        st.caption("상단 STL 객체 선택에서 개별 객체를 선택하면 그 객체만 저장합니다. 전체 객체 선택 시 통합 STL을 저장합니다.")



    with st.sidebar.expander("STL 폭/두께 강제 조절 (2.5D)", expanded=False):
        st.markdown("⚠️ 주의: 수직(Z축)으로 일정한 2.5D 형상에만 권장합니다.")

        target_offset_val = st.number_input("조절량 (mm)", min_value=-500.0, max_value=500.0, value=float(st.session_state.get("ui_target_offset", 0.0)), step=0.1, help="양수: 굵게, 음수: 얇게 (전체 두께 기준)", key="ui_target_offset")

        col1, col2 = st.columns(2)
        if col1.button("적용 및 미리보기", use_container_width=True):
            st.session_state.applied_offset_val = target_offset_val
            st.session_state.main_view = "STL 미리보기"  # 클릭 즉시 미리보기 화면으로 강제 전환
            st.rerun()

        if "mesh" in st.session_state and st.session_state.mesh is not None:
            stl_bytes = trimesh.exchange.stl.export_stl(st.session_state.mesh)
            col2.download_button(
                label="조절된 STL 저장",
                data=stl_bytes,
                file_name="adjusted_model.stl",
                mime="model/stl",
                use_container_width=True
            )


    if uploaded is not None and hasattr(uploaded, "name"):
        st.session_state.base_name = Path(uploaded.name).stem or "output"
        st.session_state.last_uploaded_name = uploaded.name
    elif "last_uploaded_name" in st.session_state:
        st.session_state.base_name = Path(st.session_state.last_uploaded_name).stem or "output"
    else:
        st.session_state.base_name = "output"

    if is_new_upload:
        st.session_state.main_view = "STL 미리보기"

if slice_clicked and st.session_state.mesh is not None:
    items = compute_slice_paths_with_travel(
        st.session_state.mesh, z_int=z_int, ref_pt_user=(ref_x, ref_y),
        trim_dist=trim_dist, min_spacing=min_spacing, auto_start=actual_auto_start,
        e_on=e_on, seq_print=seq_print, seq_group_inner=seq_group_inner,
        nozzle_width=float(st.session_state.get("nozzle_diameter_mm", 0.0)) * 0.5,
        enable_inward_offset=bool(st.session_state.get("enable_inward_offset", False)),
        skip_invalid_offset=bool(st.session_state.get("skip_invalid_offset", True)),
        thin_wall_centerline_threshold_mm=thin_wall_centerline_threshold_mm
    )
    st.session_state.paths_items = items
    st.session_state.main_view = "슬라이싱 경로 (3D)"
    segs = items_to_segments(items, e_on=e_on)
    max_seg = len(segs)
    st.session_state.paths_scrub = max_seg
    reset_anim_buffers()
    rebuild_buffers_to(segs, max_seg)
    st.session_state.paths_items_raw = items
    st.session_state.floor_applied_flag = False
    st.session_state.paths_scrub_slider = max_seg
    st.session_state.paths_scrub_input = max_seg
    if max_seg == 0:
        st.session_state.ui_banner = "슬라이싱 결과가 없습니다. STL 단위, Z 간격, 트림/레이어 폭, 최소 점 간격을 확인하세요."
    else:
        st.session_state.ui_banner = f"슬라이싱 완료: 세그먼트 {max_seg:,}개"

# ---- 사이드바: 내부 거푸집 STL 자동생성 · 저장 · 불러오기 ----
with st.sidebar.expander("거푸집 STL 자동생성 · 저장 · 불러오기", expanded=False):
    st.caption("슬라이싱된 3D TCP 경로 안쪽 형상을 따라 노즐 반지름만큼 들어간 3D 내부 거푸집 STL을 자동 생성합니다.")
    _default_r = float(st.session_state.get("nozzle_diameter_mm", 0.0)) * 0.5
    if _default_r <= 0.0:
        _default_r = 15.0
    fw_nozzle_r = st.number_input("노즐 반지름(안쪽 오프셋, mm)", min_value=0.0, max_value=500.0, value=_default_r, step=0.5, key="ui_fw_nozzle_r")
    fw_extra_gap = st.number_input("추가 여유 간격(mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.5, key="ui_fw_extra_gap")
    fw_corner_r = st.number_input("거푸집 모서리 라운드 R(mm)", min_value=0.0, max_value=300.0, value=float(st.session_state.get("fw_corner_round_mm", 0.0)), step=1.0, key="ui_fw_corner_r")
    st.session_state.fw_corner_round_mm = float(fw_corner_r)
    fw_solid_fill = st.checkbox("거푸집 내부 꽉 채우기 (솔리드)", value=bool(st.session_state.get("fw_solid_fill", True)), key="ui_fw_solid_fill")
    st.session_state.fw_solid_fill = bool(fw_solid_fill)
    fw_shell_thk = st.number_input("속빈 거푸집 벽 두께(mm)", min_value=1.0, max_value=200.0, value=float(st.session_state.get("fw_shell_thickness_mm", 15.0)), step=1.0, disabled=bool(fw_solid_fill), key="ui_fw_shell_thk")
    st.session_state.fw_shell_thickness_mm = float(fw_shell_thk)
    ccap1, ccap2 = st.columns(2)
    fw_inc_top = ccap1.checkbox("윗면 포함", value=bool(st.session_state.get("fw_include_top", True)), key="ui_fw_inc_top")
    fw_inc_bot = ccap2.checkbox("바닥면 포함", value=bool(st.session_state.get("fw_include_bottom", True)), key="ui_fw_inc_bot")
    st.session_state.fw_include_top = bool(fw_inc_top)
    st.session_state.fw_include_bottom = bool(fw_inc_bot)
    fw_bot_ext = st.number_input("바닥 연장 높이(mm)", min_value=0.0, max_value=500.0, value=0.0, step=5.0, key="ui_fw_bot_ext")
    fw_top_ext = st.number_input("상단 연장 높이(mm)", min_value=0.0, max_value=500.0, value=0.0, step=5.0, key="ui_fw_top_ext")

    if st.button("내부 거푸집 STL 자동 생성", use_container_width=True, disabled=(st.session_state.get("paths_items") is None), key="btn_gen_formwork"):
        try:
            gen_fw, gen_z_polys = generate_inner_formwork_from_paths(
                st.session_state.get("paths_items"),
                inset_mm=float(fw_nozzle_r) + float(fw_extra_gap),
                n_samples=256,
                bottom_extra_mm=float(fw_bot_ext),
                top_extra_mm=float(fw_top_ext),
                solid_fill=bool(fw_solid_fill),
                shell_thickness_mm=float(fw_shell_thk),
                corner_round_mm=float(fw_corner_r),
                include_bottom=bool(fw_inc_bot),
                include_top=bool(fw_inc_top),
            )
            st.session_state.formwork_mesh_raw = gen_fw
            st.session_state.formwork_z_polys_raw = gen_z_polys
            st.session_state.formwork_stl_name = f"{st.session_state.get('base_name', 'output')}_inner_formwork.stl"
            for _k in ("formwork_dx", "formwork_dy", "formwork_dz", "formwork_rz"):
                st.session_state[_k] = 0.0
            for _k in ("fw_split_val_x", "fw_split_val_y", "fw_split_val_z"):
                st.session_state[_k] = None
            st.session_state.main_view = "거푸집 대입"
            mode_txt = "내부 꽉 채움(솔리드)" if fw_solid_fill else f"속빈 쉘(벽 {float(fw_shell_thk):.1f}mm)"
            cap_txt = f"윗면 {'ON' if fw_inc_top else 'OFF'} · 바닥면 {'ON' if fw_inc_bot else 'OFF'}"
            st.success(f"내부 거푸집 생성 완료 ({mode_txt}, {cap_txt})!")
        except Exception as e:
            st.error(f"거푸집 자동 생성 실패: {e}")

    if st.session_state.get("formwork_mesh_raw") is not None:
        st.download_button(label="거푸집 STL 저장", data=trimesh.exchange.stl.export_stl(st.session_state.formwork_mesh_raw),
                           file_name=st.session_state.get("formwork_stl_name") or "inner_formwork.stl",
                           mime="model/stl", use_container_width=True, key="btn_dl_formwork_raw")

    fw_up = st.file_uploader("거푸집 STL 불러오기", type=["stl"], key="formwork_stl_uploader")
    if fw_up is not None:
        if st.session_state.get("formwork_stl_name") != fw_up.name or st.session_state.get("formwork_mesh_raw") is None:
            try:
                loaded_m = load_floor_mesh_from_bytes(fw_up.getvalue())
                st.session_state.formwork_mesh_raw = loaded_m
                st.session_state.formwork_z_polys_raw = None
                st.session_state.formwork_stl_name = fw_up.name
                for _k in ("formwork_dx", "formwork_dy", "formwork_dz", "formwork_rz"):
                    st.session_state[_k] = 0.0
                for _k in ("fw_split_val_x", "fw_split_val_y", "fw_split_val_z"):
                    st.session_state[_k] = None
                st.success(f"거푸집 STL 로드 완료: {fw_up.name}")
            except Exception as e:
                st.error(f"거푸집 STL 로드 실패: {e}")

# ---- 사이드바: 바닥면 STL 추종 (슬라이싱 이후 경로 Z 변형) ----
with st.sidebar.expander("바닥면 STL 추종 (전체 추종)", expanded=False):
    floor_up = st.file_uploader("바닥면 STL Import", type=["stl"], key="floor_stl_uploader", help="슬라이싱 이후 바닥면 형상에 따라 경로 Z를 전체 추종 변형합니다.")
    if floor_up is not None:
        floor_bytes = floor_up.getvalue()
        if st.session_state.get("floor_stl_name") != floor_up.name or st.session_state.get("floor_mesh_raw") is None:
            try:
                fm = load_floor_mesh_from_bytes(floor_bytes)
                st.session_state.floor_mesh_raw = fm
                st.session_state.floor_mesh = fm
                st.session_state.floor_stl_name = floor_up.name
                st.success(f"바닥면 STL 로드 완료: {floor_up.name}")
            except Exception as e:
                st.session_state.floor_mesh_raw = None
                st.session_state.floor_mesh = None
                st.error(f"바닥면 STL 로드 실패: {e}")

    st.session_state.enable_floor_conform = st.checkbox(
        "바닥면 전체 추종 활성화",
        value=bool(st.session_state.get("enable_floor_conform", True)),
        disabled=(st.session_state.get("floor_mesh_raw") is None),
        key="ui_enable_floor_conform",
    )
    st.session_state.floor_show_in_3d = st.checkbox(
        "3D 경로에 바닥면 STL 함께 표시",
        value=bool(st.session_state.get("floor_show_in_3d", True)),
        disabled=(st.session_state.get("floor_mesh_raw") is None),
        key="ui_floor_show_in_3d",
    )
    _floor_mode_options = [
        "수직 추종 (기존)",
        "법선 방향 부채꼴 (기울기 추종)",
        "상단 평탄화 + 가변 속도",
        "바닥면 평탄화 + 가변 속도 (윗면 추종)",
    ]
    _floor_mode_to_key = {
        "수직 추종 (기존)": "vertical",
        "법선 방향 부채꼴 (기울기 추종)": "normal_fan",
        "상단 평탄화 + 가변 속도": "top_flatten",
        "바닥면 평탄화 + 가변 속도 (윗면 추종)": "bottom_flatten",
    }
    _key_to_floor_mode = {v: k for k, v in _floor_mode_to_key.items()}
    _cur_mode_label = _key_to_floor_mode.get(
        st.session_state.get("floor_conform_mode", "vertical"),
        "수직 추종 (기존)",
    )
    _sel_mode_label = st.selectbox(
        "바닥면 추종 모드",
        options=_floor_mode_options,
        index=_floor_mode_options.index(_cur_mode_label),
        disabled=(st.session_state.get("floor_mesh_raw") is None or not bool(st.session_state.get("enable_floor_conform", True))),
        help="수직 추종: 기존 Z축 이동 / 법선 방향 부채꼴: 바닥 기울기(법선) 방향 적층 / 상단 평탄화 + 가변 속도: 상단 수평 보정 / 바닥면 평탄화 + 가변 속도: 바닥 수평 유지, 윗면 형상 추종 및 RAPID 속도 비례 조절",
        key="ui_floor_conform_mode",
    )
    st.session_state.floor_conform_mode = _floor_mode_to_key[_sel_mode_label]
    st.session_state.floor_auto_center_xy = st.checkbox(
        "바닥면 XY 중심을 모델에 자동 정렬",
        value=bool(st.session_state.get("floor_auto_center_xy", True)),
        disabled=(st.session_state.get("floor_mesh_raw") is None),
        help="바닥면 STL과 출력 모델의 XY 좌표 원점이 다를 때 자동으로 중심을 맞춥니다.",
        key="ui_floor_auto_center_xy",
    )
    st.session_state.floor_z_offset_mm = st.number_input(
        "바닥면 Z 오프셋 (mm)",
        value=float(st.session_state.get("floor_z_offset_mm", 0.0)),
        step=1.0,
        format="%.2f",
        disabled=(st.session_state.get("floor_mesh_raw") is None),
        key="ui_floor_z_offset_mm",
    )
    st.session_state.floor_resample_mm = st.number_input(
        "곡면 추종 리샘플링 간격 (mm)",
        min_value=1.0,
        max_value=200.0,
        value=float(st.session_state.get("floor_resample_mm", 15.0)),
        step=1.0,
        format="%.1f",
        disabled=(st.session_state.get("floor_mesh_raw") is None),
        key="ui_floor_resample_mm",
    )
    apply_floor_clicked = st.button(
        "바닥면 형상 경로 적용",
        use_container_width=True,
        disabled=(st.session_state.get("floor_mesh_raw") is None or st.session_state.get("paths_items_raw") is None),
        key="btn_apply_floor_conform",
    )
    if apply_floor_clicked:
        raw_items = st.session_state.get("paths_items_raw")
        if bool(st.session_state.get("enable_floor_conform", False)) and st.session_state.get("floor_mesh_raw") is not None:
            fm_use = st.session_state.floor_mesh_raw
            if bool(st.session_state.get("floor_auto_center_xy", True)):
                fm_use = align_floor_mesh_xy_to_items(fm_use, raw_items)
            st.session_state.floor_mesh = fm_use
            _fmode = str(st.session_state.get("floor_conform_mode", "vertical"))
            deformed_items, hit_cnt, tot_cnt, f_meta = deform_items_by_floor(
                raw_items,
                fm_use,
                z_offset_mm=float(st.session_state.get("floor_z_offset_mm", 0.0)),
                resample_step_mm=float(st.session_state.get("floor_resample_mm", 15.0)),
                conform_mode=_fmode,
                layer_height_mm=float(z_int),
                return_meta=True,
            )
            if _fmode == "bottom_flatten" and deformed_items:
                try:
                    _print_zs = [
                        np.asarray(poly, dtype=float)[:, 2]
                        for poly, _, is_tr in raw_items
                        if poly is not None and len(poly) > 0 and not is_tr
                    ]
                    if _print_zs:
                        _z_top_target = float(np.max(np.concatenate(_print_zs))) + float(st.session_state.get("floor_z_offset_mm", 0.0))
                        _dz_vis = _z_top_target - float(f_meta.get("z_floor_ref", 0.0))
                        _fm_vis = fm_use.copy()
                        _fm_vis.apply_translation([0.0, 0.0, _dz_vis])
                        st.session_state.floor_mesh = _fm_vis
                        f_meta["z_floor_ref"] = float(f_meta.get("z_floor_ref", 0.0)) + _dz_vis
                except Exception:
                    pass
            st.session_state.paths_items = deformed_items
            st.session_state.floor_applied_flag = True
            st.session_state.floor_flatten_meta = f_meta
            hit_pct = (100.0 * hit_cnt / tot_cnt) if tot_cnt > 0 else 0.0
            st.session_state.ui_banner = f"바닥면 추종 적용 완료 [{_sel_mode_label}] (투영 적중: {hit_cnt:,}/{tot_cnt:,}점, {hit_pct:.1f}%)"
        else:
            st.session_state.paths_items = raw_items
            st.session_state.floor_applied_flag = False
            st.session_state.ui_banner = "원본 수평 슬라이싱 경로 복원 완료"
        segs_f = items_to_segments(st.session_state.paths_items, e_on=e_on)
        n_segs_f = len(segs_f)
        st.session_state.paths_scrub = n_segs_f
        st.session_state.paths_scrub_slider = n_segs_f
        st.session_state.paths_scrub_input = n_segs_f
        st.session_state.view_selected_layers_only = False
        reset_anim_buffers()
        rebuild_buffers_to(segs_f, n_segs_f)
        st.session_state.main_view = "슬라이싱 경로 (3D)"
        st.rerun()

def _run_gcode_generation():
    if st.session_state.mesh is None:
        return None
    if (
        bool(st.session_state.get("enable_floor_conform", False))
        and bool(st.session_state.get("floor_applied_flag", False))
        and st.session_state.get("paths_items") is not None
    ):
        gcode_text = generate_gcode_from_deformed_items(
            st.session_state.paths_items,
            feed=feed,
            e_on=e_on,
            start_e_on=start_e_on,
            start_e_val=start_e_val,
            m30_on=m30_on,
            use_custom_range=bool(st.session_state.get("use_point_range", False)),
            custom_start_idx=int(st.session_state.get("custom_pt_start", 1)),
            custom_end_idx=int(st.session_state.get("custom_pt_end", 64000)),
        )
        st.session_state.gcode_text = gcode_text
        st.session_state.ui_banner = "G-code ready (바닥면 추종 경로 적용)"
    else:
        gcode_text = generate_gcode(
            st.session_state.mesh, z_int=z_int, feed=feed, ref_pt_user=(ref_x, ref_y),
            e_on=e_on, start_e_on=start_e_on, start_e_val=start_e_val,
            trim_dist=trim_dist, min_spacing=min_spacing, auto_start=actual_auto_start, m30_on=m30_on,
            seq_print=seq_print, seq_group_inner=seq_group_inner,
            nozzle_width=float(st.session_state.get("nozzle_diameter_mm", 0.0)) * 0.5,
            enable_inward_offset=bool(st.session_state.get("enable_inward_offset", False)),
            skip_invalid_offset=bool(st.session_state.get("skip_invalid_offset", True)),
            thin_wall_centerline_threshold_mm=thin_wall_centerline_threshold_mm,
            use_custom_range=bool(st.session_state.get("use_point_range", False)),
            custom_start_idx=int(st.session_state.get("custom_pt_start", 1)),
            custom_end_idx=int(st.session_state.get("custom_pt_end", 64000))
        )
        st.session_state.gcode_text = gcode_text
        st.session_state.ui_banner = "G-code ready"
    return gcode_text

gen_clicked = st.sidebar.button("G-code 생성", use_container_width=True, disabled=not KEY_OK)
if gen_clicked and not KEY_OK:
    st.sidebar.warning("라이선스키를 입력해야 코드생성 및 부가기능을 사용할 수 있습니다.")

if KEY_OK and gen_clicked and st.session_state.mesh is not None:
    _run_gcode_generation()

if st.session_state.get("gcode_text"):
    base = st.session_state.get("base_name", "output")
    st.sidebar.download_button("G-code 저장", st.session_state.gcode_text,
                               file_name=f"{base}.gcode", mime="text/plain",
                               use_container_width=True)
# =========================
# Rapid(MODX) - Mapping Presets + Converter
# =========================
def _fmt_pos(v: float) -> str:
    if abs(v) < 5e-5: v = 0.0
    s = f"{v:+.1f}"
    sign = s[0]
    intpart, dec = s[1:].split(".")
    intpart = intpart.zfill(4)
    return f"{sign}{intpart}.{dec}"

def _fmt_ang(v: float) -> str:
    if abs(v) < 5e-5: v = 0.0
    s = f"{v:+.1f}"
    sign = s[0]
    intpart, dec = s[1:].split(".")
    intpart = intpart.zfill(3)
    return f"{sign}{intpart}.{dec}" 

def _fmt_ext(v: float, z: int) -> str:
    if abs(v) < 5e-5: v = 0.0
    s = f"{abs(v):.1f}"
    intpart, dec = s.split(".")
    return f"{intpart.zfill(z)}.{dec}"

def _linmap(val: float, a0: float, a1: float, b0: float, b1: float) -> float:
    if abs(a1 - a0) < 1e-12: return float(b0)
    t = (val - a0) / (a1 - a0)
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return float(b0 + t * (b1 - b0))

DEFAULT_PRESET = {
    "0": {
        "X": {"in": [0.0, 6500.0], "A3_out": [0.0, 500.0]},
        "Y": {"in": [0.0, 1000.0]},
        "Z": {"in": [0.0, 3000.0], "A4_out": [0.0, 1000.0]},
    },
    "90": {
        "X": {"in": [0.0, 6500.0]},
        "Y": {"in": [0.0, 1000.0], "A3_out": [0.0, 500.0]},
        "Z": {"in": [0.0, 3000.0], "A4_out": [0.0, 1000.0]},
    },
    "-90": {
        "X": {"in": [0.0, 6500.0]},
        "Y": {"in": [0.0, 1000.0], "A3_out": [0.0, 500.0]},
        "Z": {"in": [0.0, 3000.0], "A4_out": [0.0, 1000.0]},
    },
}

def _deepcopy_preset(p: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(p))

if "mapping_preset" not in st.session_state:
    st.session_state.mapping_preset = _deepcopy_preset(DEFAULT_PRESET)

PAD_LINE = '+0000.0,+0000.0,+0000.0,+000.0,+000.0,+000.0,0000.0,000.0,000.0,0000.0,000,000'
MAX_LINES = 64000

def _extract_xyz_lines_count(gcode_text: str) -> int:
    cnt = 0
    for raw in gcode_text.splitlines():
        t = raw.strip()
        if not (t.startswith(("G0","G00","G1","G01"))):
            continue
        has_xyz = any(p.startswith(("X","Y","Z")) for p in t.split())
        if has_xyz:
            cnt += 1
    return cnt

def _apply_const_speed_profile_on_nodes(
    nodes: List[Dict[str, Any]], axis_key: str, coord_key: str, coord_min: float, coord_max: float,
    axis_at_min: float, axis_at_max: float, speed_mm_s: float = 200.0, deadband_mm: float = 11.0,
    eps_mm: float = 0.5, apply_print_only: bool = False, travel_interp: bool = True, step_mm: float = 0.0, step_round: str = "floor"
) -> None:
    if not nodes or axis_key not in ("a1", "a2"): return
    n = len(nodes)
    if n == 0: return

    coord_min = float(coord_min)
    coord_max = float(coord_max)
    axis_at_min = float(axis_at_min)
    axis_at_max = float(axis_at_max)
    eps = float(max(0.0, eps_mm))
    span = float(coord_max - coord_min)
    span_abs = abs(span)

    if span_abs <= 1e-9:
        for nd in nodes: nd[axis_key] = float(axis_at_min)
        return

    def _at_min(c: float) -> bool: return c <= coord_min + eps
    def _at_max(c: float) -> bool: return c >= coord_max - eps

    def _snap_linear(c: float) -> float:
        if _at_min(c): return float(axis_at_min)
        if _at_max(c): return float(axis_at_max)
        t = (c - coord_min) / span_abs
        t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
        return float(axis_at_min + t * (axis_at_max - axis_at_min))

    def _snap_step(c: float) -> float:
        if _at_min(c): return float(axis_at_min)
        if _at_max(c): return float(axis_at_max)
        t = (c - coord_min) / span_abs
        t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
        dt = float(step_mm) / span_abs if step_mm is not None else 0.0
        if dt <= 1e-12: return _snap_linear(c)

        if step_round == "round": tq = round(t / dt) * dt
        elif step_round == "ceil": tq = math.ceil(t / dt) * dt
        else: tq = math.floor(t / dt) * dt
        tq = 0.0 if tq < 0.0 else 1.0 if tq > 1.0 else tq
        return float(axis_at_min + tq * (axis_at_max - axis_at_min))

    use_step = (step_mm is not None) and (float(step_mm) > 0.0)
    snap_for_coord = _snap_step if use_step else _snap_linear
    extr_node = [bool(nd.get("extr", False)) for nd in nodes]

    for i in range(n):
        c = float(nodes[i].get(coord_key, 0.0))
        target_val = snap_for_coord(c)
        if apply_print_only and not extr_node[i]:
            if travel_interp: nodes[i][axis_key] = target_val
            else: nodes[i][axis_key] = nodes[i-1][axis_key] if i > 0 else target_val
        else: nodes[i][axis_key] = target_val

    if travel_interp and apply_print_only:
        active_node = extr_node
        if any(active_node):
            i = 0
            while i < n:
                if active_node[i]:
                    i += 1; continue
                t0 = i
                while i < n and not active_node[i]: i += 1
                t1 = i - 1

                prev_idx = t0 - 1 if (t0 - 1) >= 0 else None
                next_idx = i if i < n else None
                if prev_idx is None or next_idx is None:
                    base = float(nodes[prev_idx][axis_key]) if prev_idx is not None else (
                        float(nodes[next_idx][axis_key]) if next_idx is not None else float(axis_at_min)
                    )
                    for k in range(t0, t1 + 1): nodes[k][axis_key] = base
                    continue

                a0 = float(nodes[prev_idx][axis_key])
                a1 = float(nodes[next_idx][axis_key])
                total = max(1, (t1 - t0 + 1))
                for kk, k in enumerate(range(t0, t1 + 1)):
                    u = (kk + 1) / float(total + 1)
                    nodes[k][axis_key] = float(a0 + (a1 - a0) * u)

def convert_gcode_to_rapid(
    gcode_text: str, rx: float, ry: float, rz: float, preset: Dict[str, Any], swap_a3_a4: bool = False,
    enable_a1_const: bool = False, enable_a2_const: bool = False, enable_a3: bool = False, enable_a4: bool = False,
    x_min: float = 0.0, x_max: float = 6000.0, a1_at_xmin: float = 4000.0, a1_at_xmax: float = 0.0,
    y_min: float = 0.0, y_max: float = 1000.0, a2_at_ymin: float = 0.0, a2_at_ymax: float = 4000.0,
    speed_mm_s: float = 200.0, boundary_eps_mm: float = 0.5, apply_print_only: bool = False,
    travel_interp: bool = True, singularity_avoid: bool = False, singularity_z_trigger: float = 0.0, singularity_lift_z: float = 300.0,
    use_custom_endpoints: bool = False,
    start_pt: Dict[str, float] = None,
    end_pt: Dict[str, float] = None,
    auto_ext: bool = True,
    floor_mesh=None,
    enable_floor_tilt: bool = False,
    floor_tilt_gain: float = 1.0,
    floor_max_tilt_deg: float = 15.0,
    floor_invert_rx: bool = False,
    floor_invert_ry: bool = False,
    floor_smooth_window: int = 3,
    floor_conform_mode: str = "vertical",
    flatten_z_floor_ref: float = 0.0,
    flatten_layer_count: int = 1,
    flatten_layer_height_mm: float = 15.0,
    unlimited_csv: bool = False,
    return_raw_lines: bool = False,
):
    slice_max_lines = (MAX_LINES - 2) if use_custom_endpoints else MAX_LINES
    key = "0" if abs(rz - 0.0) < 1e-6 else ("90" if abs(rz - 90.0) < 1e-6 else ("-90" if abs(rz + 90.0) < 1e-6 else None))
    P = preset.get(key, {}) if key is not None else {}

    def gi(d: Dict[str, Any], path: list, default: float) -> float:
        try:
            cur = d
            for k in path[:-1]: cur = cur[k]
            return float(cur[path[-1]])
        except Exception: return float(default)

    x0, x1 = gi(P, ["X","in",0], 0.0), gi(P, ["X","in",1], 1.0)
    y0, y1 = gi(P, ["Y","in",0], 0.0), gi(P, ["Y","in",1], 1.0)
    z0, z1 = gi(P, ["Z","in",0], 0.0), gi(P, ["Z","in",1], 1.0)
    a4_0, a4_1 = gi(P, ["Z","A4_out",0], 0.0), gi(P, ["Z","A4_out",1], 0.0)

    a3_on_x = bool(enable_a3) and ("A3_out" in P.get("X", {}))
    a3_on_y = bool(enable_a3) and ("A3_out" in P.get("Y", {}))
    a3x_0, a3x_1 = (gi(P, ["X","A3_out",0], 0.0), gi(P, ["X","A3_out",1], 0.0)) if a3_on_x else (0.0, 0.0)
    a3y_0, a3y_1 = (gi(P, ["Y","A3_out",0], 0.0), gi(P, ["Y","A3_out",1], 0.0)) if a3_on_y else (0.0, 0.0)

    frx, fry, frz = _fmt_ang(rx), _fmt_ang(ry), _fmt_ang(rz)
    have_prev = False; prev_x = prev_y = prev_z = 0.0; prev_e = None; cur_a3 = 0.0
    singularity_a4_offset = 0.0; singularity_applied = False

    xs_out, ys_out, zs_out, raw_xs, raw_ys = [], [], [], [], []
    a1_list, a2_list, a3_list, a4_list, is_extruding_list = [], [], [], [], []

    for raw in gcode_text.splitlines():
        t = raw.strip()
        if not t or not t.startswith(("G0","G00","G1","G01")): continue
        cx, cy, cz = prev_x, prev_y, prev_z
        ce = None; has_any = False
        for p in t.split():
            if p.startswith("X"):
                try: cx = float(p[1:]); has_any = True
                except: pass
            elif p.startswith("Y"):
                try: cy = float(p[1:]); has_any = True
                except: pass
            elif p.startswith("Z"):
                try: cz = float(p[1:]); has_any = True
                except: pass
            elif p.startswith("E"):
                try: ce = float(p[1:])
                except: ce = None
        if not has_any: continue

        is_extruding = False
        if ce is not None and ce > 1e-12:
            is_extruding = True
        if ce is not None: prev_e = ce

        a4_nominal = _linmap(cz, z0, z1, a4_0, a4_1) if bool(enable_a4) else 0.0
        a4_abs = a4_nominal - singularity_a4_offset if bool(enable_a4) else 0.0
        x_out, y_out, z_out = cx, cy, cz - a4_abs
        curr_h_raw = float(z_out + a4_abs)

        if key == "0" and a3_on_x: cur_a3 = _linmap(cx, x0, x1, a3x_0, a3x_1); x_out = cx - cur_a3
        elif key == "90" and a3_on_y: cur_a3 = _linmap(cy, y0, y1, a3y_0, a3y_1); y_out = cy - cur_a3
        elif key == "-90" and a3_on_y: cur_a3 = _linmap(cy, y0, y1, a3y_0, a3y_1); y_out = cy + cur_a3
        else: cur_a3 = 0.0

        if (bool(enable_a4) and bool(singularity_avoid) and (not singularity_applied) and curr_h_raw >= float(singularity_z_trigger) - 1e-9):
            z_bump = float(singularity_lift_z)
            trigger_a4_after = float(a4_nominal) - (singularity_a4_offset + z_bump)
            if trigger_a4_after < 0.0:
                raise ValueError("싱귤러리티 회피 불가: A4 값이 음수가 됩니다. 강제 상승/하강 수치를 조정하세요.")
            singularity_a4_offset += z_bump
            singularity_applied = True
            a4_abs = a4_nominal - singularity_a4_offset
            z_out = cz - a4_abs

            if key == "0" and a3_on_x: cur_a3 = _linmap(cx, x0, x1, a3x_0, a3x_1); x_out = cx - cur_a3; y_out = cy
            elif key == "90" and a3_on_y: cur_a3 = _linmap(cy, y0, y1, a3y_0, a3y_1); x_out = cx; y_out = cy - cur_a3
            elif key == "-90" and a3_on_y: cur_a3 = _linmap(cy, y0, y1, a3y_0, a3y_1); x_out = cx; y_out = cy + cur_a3
            else: cur_a3 = 0.0; x_out = cx; y_out = cy

        have_prev = True
        raw_xs.append(float(cx)); raw_ys.append(float(cy))
        xs_out.append(float(x_out)); ys_out.append(float(y_out)); zs_out.append(float(z_out))
        a1_list.append(0.0); a2_list.append(0.0); a3_list.append(float(cur_a3)); a4_list.append(float(a4_abs))
        is_extruding_list.append(bool(is_extruding))

        if (not unlimited_csv) and (not return_raw_lines) and (len(xs_out) >= slice_max_lines): break
        prev_x, prev_y, prev_z = cx, cy, cz

    if len(xs_out) == 0:
        lines_out = [PAD_LINE] * MAX_LINES
        ts = datetime.now().strftime("%Y-%m-%d %p %I:%M:%S")
        return (f"MODULE Converted\n!*** Generated {ts}\nVAR string sFileCount:=\"{MAX_LINES}\";\n"
                f"VAR string d3dpDynLoad{{{MAX_LINES}}}:=[\n" + ",\n".join(f'"{ln}"' for ln in lines_out) + "\n];\nENDMODULE\n")

    nodes = [{"x": xs_out[i], "y": ys_out[i], "z": zs_out[i], "raw_x": raw_xs[i], "raw_y": raw_ys[i],
              "a1": a1_list[i], "a2": a2_list[i], "a3": a3_list[i], "a4": a4_list[i], "extr": is_extruding_list[i]} for i in range(len(xs_out))]

    if bool(enable_a1_const):
        _apply_const_speed_profile_on_nodes(nodes, "a1", "raw_x", x_min, x_max, a1_at_xmin, a1_at_xmax, speed_mm_s, 11.0, boundary_eps_mm, apply_print_only, travel_interp)
    if bool(enable_a2_const):
        use_step = bool(st.session_state.get("extconsta2usestep", False))
        _apply_const_speed_profile_on_nodes(nodes, "a2", "raw_y", y_min, y_max, a2_at_ymin, a2_at_ymax, speed_mm_s, 11.0, boundary_eps_mm, apply_print_only, travel_interp,
                                            float(st.session_state.get("extconsta2stepmm", 0.0)) if use_step else 0.0)

    def _calc_endpoint_axes(pt_dict: Dict[str, float]):
        if pt_dict is None: return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        raw_x = float(pt_dict.get("x", 0.0))
        raw_y = float(pt_dict.get("y", 0.0))
        raw_z = float(pt_dict.get("z", 0.0))
        if auto_ext:
            # 1) A4 및 Z 계산 (A4 매핑 연동)
            a4_nom = _linmap(raw_z, z0, z1, a4_0, a4_1) if bool(enable_a4) else 0.0
            a4_val = a4_nom
            calc_z = raw_z - a4_val
            # 2) A3 및 X/Y 계산 (A3 매핑 연동)
            calc_x, calc_y = raw_x, raw_y
            if key == "0" and a3_on_x:
                a3_val = _linmap(raw_x, x0, x1, a3x_0, a3x_1)
                calc_x = raw_x - a3_val
            elif key == "90" and a3_on_y:
                a3_val = _linmap(raw_y, y0, y1, a3y_0, a3y_1)
                calc_y = raw_y - a3_val
            elif key == "-90" and a3_on_y:
                a3_val = _linmap(raw_y, y0, y1, a3y_0, a3y_1)
                calc_y = raw_y + a3_val
            else:
                a3_val = 0.0
            # 3) A1 계산 (A1 등속/위치 매핑 연동)
            if bool(enable_a1_const):
                span1 = abs(float(x_max) - float(x_min))
                if span1 <= 1e-9: a1_val = float(a1_at_xmin)
                else:
                    t1 = (raw_x - float(x_min)) / span1
                    t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                    a1_val = float(a1_at_xmin) + t1 * (float(a1_at_xmax) - float(a1_at_xmin))
            else:
                a1_val = float(pt_dict.get("a1", 0.0))
            # 4) A2 계산 (A2 등속/위치 매핑 연동)
            if bool(enable_a2_const):
                span2 = abs(float(y_max) - float(y_min))
                if span2 <= 1e-9: a2_val = float(a2_at_ymin)
                else:
                    t2 = (raw_y - float(y_min)) / span2
                    t2 = 0.0 if t2 < 0.0 else (1.0 if t2 > 1.0 else t2)
                    a2_val = float(a2_at_ymin) + t2 * (float(a2_at_ymax) - float(a2_at_ymin))
            else:
                a2_val = float(pt_dict.get("a2", 0.0))
            return calc_x, calc_y, calc_z, a1_val, a2_val, a3_val, a4_val
        else:
            return raw_x, raw_y, raw_z, float(pt_dict.get("a1", 0.0)), float(pt_dict.get("a2", 0.0)), float(pt_dict.get("a3", 0.0)), float(pt_dict.get("a4", 0.0))

    lines_out = []
    # [1] 시작 이동점 추가 (A1~A4 옵션 적용)
    if use_custom_endpoints and start_pt is not None:
        sx, sy, sz, sa1, sa2, sa3, sa4 = _calc_endpoint_axes(start_pt)
        sa3_v, sa4_v = (sa4, sa3) if swap_a3_a4 else (sa3, sa4)
        s_line = f"{_fmt_pos(sx)},{_fmt_pos(sy)},{_fmt_pos(sz)},{frx},{fry},{frz},{_fmt_ext(sa1, 4)},{_fmt_ext(sa2, 3)},{_fmt_ext(sa3_v, 3)},{_fmt_ext(sa4_v, 4)},000,{int(speed_mm_s):03d}"
        lines_out.append(s_line)

    if bool(enable_floor_tilt) and len(nodes) > 0:
        node_normals = compute_layer_normals_from_nodes(
            nodes,
            layer_height_mm=float(flatten_layer_height_mm),
        )
        rx_arr, ry_arr = compute_nozzle_angles_from_normals(
            node_normals,
            base_rx=rx,
            base_ry=ry,
            rz_deg=rz,
            tilt_gain=floor_tilt_gain,
            max_tilt_deg=floor_max_tilt_deg,
            invert_rx=floor_invert_rx,
            invert_ry=floor_invert_ry,
            smooth_window=floor_smooth_window,
        )
    else:
        rx_arr = None
        ry_arr = None

    if floor_conform_mode in ("top_flatten", "bottom_flatten") and floor_mesh is not None and len(nodes) > 0:
        xy_nodes_spd = np.array([[nd["raw_x"], nd["raw_y"]] for nd in nodes], dtype=float)
        z_floor_nodes, _, _ = query_floor_surface(floor_mesh, xy_nodes_spd, default_z=float(flatten_z_floor_ref))
        denom_layers = max(int(flatten_layer_count) - 1, 1)
        h0 = max(float(flatten_layer_height_mm), 1e-3)
        if floor_conform_mode == "top_flatten":
            h_local = h0 - (z_floor_nodes - float(flatten_z_floor_ref)) / float(denom_layers)
        else:
            h_local = h0 + (z_floor_nodes - float(flatten_z_floor_ref)) / float(denom_layers)
        h_local_safe = np.maximum(h_local, 1e-3)
        speed_arr = float(speed_mm_s) * (h0 / h_local_safe)
        if floor_conform_mode == "bottom_flatten":
            z_nodes_spd = np.array([float(nd.get("raw_z", nd.get("z", 0.0))) for nd in nodes], dtype=float)
            z_first_layer = float(np.min(z_nodes_spd))
            speed_arr[np.abs(z_nodes_spd - z_first_layer) <= 0.5] = float(speed_mm_s)
    else:
        speed_arr = None

    max_body_lines = (MAX_LINES - 1) if use_custom_endpoints else MAX_LINES
    for idx_nd, nd in enumerate(nodes):
        if len(lines_out) >= max_body_lines: break
        x, y, z = _fmt_pos(nd["x"]), _fmt_pos(nd["y"]), _fmt_pos(nd["z"])
        a3_v, a4_v = (nd["a4"], nd["a3"]) if swap_a3_a4 else (nd["a3"], nd["a4"])
        a1s, a2s, a3s, a4s = _fmt_ext(nd["a1"], 4), _fmt_ext(nd["a2"], 3), _fmt_ext(a3_v, 3), _fmt_ext(a4_v, 4)
        mat_val = "001" if nd["extr"] else "000"
        if speed_arr is not None:
            spd_int = max(1, int(round(float(speed_arr[idx_nd]))))
            spd_val = f"{spd_int:03d}"
        else:
            spd_val = f"{int(speed_mm_s):03d}"
        if rx_arr is not None:
            nd_frx, nd_fry = _fmt_ang(float(rx_arr[idx_nd])), _fmt_ang(float(ry_arr[idx_nd]))
        else:
            nd_frx, nd_fry = frx, fry
        lines_out.append(f"{x},{y},{z},{nd_frx},{nd_fry},{frz},{a1s},{a2s},{a3s},{a4s},{mat_val},{spd_val}")

    # [2] 종료 이동점 추가 (A1~A4 옵션 적용)
    if use_custom_endpoints and end_pt is not None:
        ex, ey, ez, ea1, ea2, ea3, ea4 = _calc_endpoint_axes(end_pt)
        ea3_v, ea4_v = (ea4, ea3) if swap_a3_a4 else (ea3, ea4)
        e_line = f"{_fmt_pos(ex)},{_fmt_pos(ey)},{_fmt_pos(ez)},{frx},{fry},{frz},{_fmt_ext(ea1, 4)},{_fmt_ext(ea2, 3)},{_fmt_ext(ea3_v, 3)},{_fmt_ext(ea4_v, 4)},000,{int(speed_mm_s):03d}"
        lines_out.append(e_line)

    if return_raw_lines:
        return lines_out

    if unlimited_csv:
        csv10_rows = []
        for _ln in lines_out:
            _p = [x.strip() for x in _ln.split(",")]
            if len(_p) >= 12:
                try:
                    _zt = float(_p[2]) + float(_p[8])
                    _zs = f"{_zt:.2f}"
                except Exception:
                    _zs = _p[2]
                csv10_rows.append(",".join([_p[0], _p[1], _zs, _p[3], _p[4], _p[5], _p[6], _p[7], _p[10], _p[11]]))
        return "\r\n".join(csv10_rows) + ("\r\n" if csv10_rows else "")

    while len(lines_out) < MAX_LINES: lines_out.append(PAD_LINE)

    ts = datetime.now().strftime("%Y-%m-%d %p %I:%M:%S")
    header = ("MODULE Converted\n!*** Generated {0} by Gcode→RAPID converter.\n"
              "!*** data3dp: X(mm), Y(mm), Z(mm), Rx(deg), Ry(deg), Rz(deg), A1,A2,A3,A4,Pump,Speed\n").format(ts)
    open_decl = f'VAR string sFileCount:="{MAX_LINES}";\nVAR string d3dpDynLoad{{{MAX_LINES}}}:=[\n'
    body = ",\n".join(f'"{ln}"' for ln in lines_out) + "\n"
    return header + open_decl + body + "];\nENDMODULE\n"


def _build_split_modx_zip(lines_all, base_name: str, chunk_size: int = 50000,
                          apply_a3_mode6: bool = True,
                          wobj_x: float = -5900.0, wobj_y: float = 1700.0,
                          tool_y_off: float = 127.0, a3_rz_off: float = 0.0,
                          a3_share_ratio: float = 0.5, a3_min: float = 0.0, a3_max: float = 500.0,
                          a4_share_ratio: float = 0.35, a4_min: float = 0.0, a4_max: float = 1000.0,
                          real_robot: bool = False):
    import io, zipfile, math
    ts = datetime.now().strftime("%Y-%m-%d %p %I:%M:%S")
    parsed_all = []
    min_r = 1e18
    max_r = -1e18
    for ln in lines_all:
        parts = [p.strip() for p in ln.split(",")]
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except Exception:
                vals.append(0.0)
        while len(vals) < 12:
            vals.append(0.0)
        px, py, pz = vals[0], vals[1], vals[2]
        rx, ry, rz = vals[3], vals[4], vals[5]
        a1, a2 = vals[6], vals[7]
        if len(parts) <= 10:
            a4 = 0.0
            spd = vals[9] if vals[9] > 0 else 200.0
        else:
            a4 = vals[9]
            spd = vals[11] if vals[11] > 0 else 200.0
        dx = wobj_x + px + a1
        dy = wobj_y + py + a2
        c_rad = math.hypot(dx, dy)
        if c_rad < min_r:
            min_r = c_rad
        if c_rad > max_r:
            max_r = c_rad
        parsed_all.append((px, py, pz, rx, ry, rz, a1, a2, a4, spd, dx, dy, c_rad))

    r_span = max_r - min_r
    eff_a3_ratio = min(a3_share_ratio, a3_max / r_span) if r_span > 1e-6 else 0.0

    total_parts = max(1, (len(parsed_all) + chunk_size - 1) // chunk_size)
    buf = io.BytesIO()
    stream_lines = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p_idx in range(total_parts):
            chunk = parsed_all[p_idx * chunk_size : (p_idx + 1) * chunk_size]
            slot = "A" if (p_idx % 2 == 0) else "B"
            n = len(chunk)
            pts_lines = []
            spd_lines = []
            for (px, py, pz, rx, ry, rz, a1, a2, a4, spd, dx, dy, c_rad) in chunk:
                if apply_a3_mode6:
                    if c_rad > tool_y_off:
                        sin_arg = max(-1.0, min(1.0, tool_y_off / c_rad))
                        c_rz = math.degrees(math.atan2(dy, dx) + math.asin(sin_arg)) + a3_rz_off
                    else:
                        c_rz = math.degrees(math.atan2(dy, dx)) + a3_rz_off
                    applied_a3 = max(a3_min, min(a3_max, (c_rad - min_r) * eff_a3_ratio))
                    rad_rz = math.radians(c_rz)
                    comp_x = px - applied_a3 * math.cos(rad_rz)
                    comp_y = py - applied_a3 * math.sin(rad_rz)
                    z_total = pz + a4
                    target_a4 = max(a4_min, min(a4_max, z_total * a4_share_ratio))
                    z_rob = z_total - target_a4
                    use_rz = c_rz
                    eax_c = applied_a3 if real_robot else 0.0
                    eax_e = 0.0 if real_robot else applied_a3
                else:
                    comp_x, comp_y, z_rob = px, py, pz
                    target_a4 = a4
                    use_rz = rz
                    eax_c, eax_e = 0.0, 0.0
                hrx = math.radians(rx * 0.5)
                hry = math.radians(ry * 0.5)
                hrz = math.radians(use_rz * 0.5)
                cx, sx = math.cos(hrx), math.sin(hrx)
                cy, sy = math.cos(hry), math.sin(hry)
                cz, sz = math.cos(hrz), math.sin(hrz)
                q1 = cx*cy*cz + sx*sy*sz
                q2 = sx*cy*cz - cx*sy*sz
                q3 = cx*sy*cz + sx*cy*sz
                q4 = cx*cy*sz - sx*sy*cz
                pts_lines.append(
                    f"[[{comp_x:.3f},{comp_y:.3f},{z_rob:.3f}],[{q1:.6f},{q2:.6f},{q3:.6f},{q4:.6f}],[0,0,0,0],[{a1:.3f},{a2:.3f},{eax_c:.3f},{target_a4:.3f},{eax_e:.3f},9E9]]"
                )
                spd_lines.append(f"{spd:.1f}")
                stream_lines.append(f"[[[{comp_x:.3f},{comp_y:.3f},{z_rob:.3f}],[{q1:.6f},{q2:.6f},{q3:.6f},{q4:.6f}],[0,0,0,0],[{a1:.3f},{a2:.3f},{a3_lin:.3f},{target_a4:.3f},{a3_lin:.3f},9E9]],{spd:.1f}]")
            header = (
                f"MODULE Part{slot}\n"
                f"!*** Generated {ts} Zero-Parse Robtarget PingPong Part {p_idx+1}/{total_parts} (Slot {slot}, {n} pts)\n"
                f"CONST num nPartCount{slot}:={n};\n"
                f"CONST robtarget pPart{slot}{{{n}}}:=[\n"
            )
            pts_body = ",\n".join(pts_lines) + "\n];\n"
            spd_rows = [",".join(spd_lines[k:k+20]) for k in range(0, len(spd_lines), 20)]
            spd_decl = f"CONST num vPart{slot}{{{n}}}:=[\n" + ",\n".join(spd_rows) + "\n];\n"
            accessors = (
                f"    PROC rGetCount{slot}(INOUT num nOut)\n"
                f"        nOut:=nPartCount{slot};\n"
                f"    ENDPROC\n"
                f"    PROC rGetPoint{slot}(num idx, INOUT robtarget pOut, INOUT num vOut)\n"
                f"        pOut:=pPart{slot}{{idx}};\n"
                f"        vOut:=vPart{slot}{{idx}};\n"
                f"    ENDPROC\n"
            )
            modx_str = header + pts_body + spd_decl + accessors + "ENDMODULE\n"
            part_name = f"{base_name}_{p_idx+1:02d}.modx"
            zf.writestr(part_name, modx_str.encode("utf-8"))
        zf.writestr("stream_path.txt", "\n".join(stream_lines) + "\n")
    return buf.getvalue(), total_parts

# ---- 사이드바: Rapid UI ----
st.sidebar.markdown("---")
rapid_clicked = st.sidebar.button("R-code 생성", use_container_width=True, disabled=not KEY_OK)
if rapid_clicked and not KEY_OK:
    st.sidebar.warning("인증키를 입력해야 R-code 생성을 사용할 수 있습니다.")
if KEY_OK and rapid_clicked:
    st.session_state.show_rapid_panel = True

if KEY_OK and st.session_state.show_rapid_panel:
        with st.sidebar.expander("Rapid 설정", expanded=True):
            st.session_state.rapid_rx = st.number_input("Rx (deg)", value=float(st.session_state.rapid_rx), step=0.1, format="%.2f")
            st.session_state.rapid_ry = st.number_input("Ry (deg)", value=float(st.session_state.rapid_ry), step=0.1, format="%.2f")
            rz_preset = st.selectbox("Rz (deg) 프리셋", options=[0.00, 90.0, -90.0],
                                     index={0.00:0, 90.0:1, -90.0:2}.get(float(st.session_state.get("rapid_rz", 0.0)), 0))
            st.session_state.rapid_rz = float(rz_preset)

        with st.sidebar.expander("외부축 (A1/A2 등속 왕복 · 경계정지)", expanded=True):
            st.caption("X/Y 입력 범위를 실제 외부축 A1/A2 위치로 매핑합니다.")
            st.session_state.ext_const_apply_print_only = False
            st.session_state.ext_const_travel_interp = True
            st.session_state.extconsta2usestep = False

            st.markdown("**A1 설정 (X → A1)**")
            st.session_state.ext_const_enable_a1 = st.checkbox("A1 사용", value=bool(st.session_state.ext_const_enable_a1))
            cols = st.columns(2)
            st.session_state.ext_const_xmin = cols[0].number_input("X 입력 최소값 (mm)", value=float(st.session_state.ext_const_xmin), step=50.0, format="%.3f")
            st.session_state.ext_const_xmax = cols[1].number_input("X 입력 최대값 (mm)", value=float(st.session_state.ext_const_xmax), step=50.0, format="%.3f")
            cols2 = st.columns(2)
            st.session_state.ext_const_a1_at_xmin = cols2[0].number_input("A1 최소 위치", value=float(st.session_state.ext_const_a1_at_xmin), step=50.0, format="%.3f")
            st.session_state.ext_const_a1_at_xmax = cols2[1].number_input("A1 최대 위치", value=float(st.session_state.ext_const_a1_at_xmax), step=50.0, format="%.3f")

            st.markdown("**A2 설정 (Y → A2)**")
            st.session_state.ext_const_enable_a2 = st.checkbox("A2 사용", value=bool(st.session_state.ext_const_enable_a2))
            cols3 = st.columns(2)
            st.session_state.ext_const_ymin = cols3[0].number_input("Y 입력 최소값 (mm)", value=float(st.session_state.ext_const_ymin), step=50.0, format="%.3f")
            st.session_state.ext_const_ymax = cols3[1].number_input("Y 입력 최대값 (mm)", value=float(st.session_state.ext_const_ymax), step=50.0, format="%.3f")
            cols4 = st.columns(2)
            st.session_state.ext_const_a2_at_ymin = cols4[0].number_input("A2 최소 위치", value=float(st.session_state.ext_const_a2_at_ymin), step=50.0, format="%.3f")
            st.session_state.ext_const_a2_at_ymax = cols4[1].number_input("A2 최대 위치", value=float(st.session_state.ext_const_a2_at_ymax), step=50.0, format="%.3f")

            with st.expander("고급 설정", expanded=False):
                st.session_state.ext_const_speed_mm_s = st.number_input("축 기준 속도 (mm/s)", min_value=1.0, max_value=2000.0, value=float(st.session_state.ext_const_speed_mm_s), step=10.0, format="%.1f")
                st.session_state.ext_const_eps_mm = st.number_input("경계 허용값 eps (mm)", min_value=0.0, max_value=50.0, value=float(st.session_state.ext_const_eps_mm), step=0.1, format="%.2f")

            def edit_axis(title_key: str, axis_key: str):
                use_a3 = bool(st.session_state.get("ext_use_a3", False))
                use_a4 = bool(st.session_state.get("ext_use_a4", False))
                visible = False
                if axis_key == "Z" and use_a4: visible = True
                elif title_key == "0" and axis_key == "X" and use_a3: visible = True
                elif title_key in ("90", "-90") and axis_key == "Y" and use_a3: visible = True
                if not visible: return

                st.write(f"Rz {title_key} · {axis_key}")
                if title_key not in st.session_state.mapping_preset: st.session_state.mapping_preset[title_key] = {}
                if axis_key not in st.session_state.mapping_preset[title_key]: st.session_state.mapping_preset[title_key][axis_key] = {}

                PAX = st.session_state.mapping_preset[title_key][axis_key]
                base = DEFAULT_PRESET.get(title_key, {}).get(axis_key, {})
                if "in" not in PAX: PAX["in"] = list(base.get("in", [0.0, 0.0]))

                cols_in = st.columns(2)
                in0 = cols_in[0].number_input("in0", value=float(PAX["in"][0]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_in0")
                in1 = cols_in[1].number_input("in1", value=float(PAX["in"][1]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_in1")
                PAX["in"] = [float(in0), float(in1)]

                cols_out = st.columns(2)
                if axis_key in ("X", "Y"):
                    if "A3_out" not in PAX: PAX["A3_out"] = list(base.get("A3_out", [0.0, 0.0]))
                    a30 = cols_out[0].number_input("A3out0", value=float(PAX["A3_out"][0]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_a30")
                    a31 = cols_out[1].number_input("A3out1", value=float(PAX["A3_out"][1]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_a31")
                    PAX["A3_out"] = [float(a30), float(a31)]
                elif axis_key == "Z":
                    if "A4_out" not in PAX: PAX["A4_out"] = list(base.get("A4_out", [0.0, 0.0]))
                    a40 = cols_out[0].number_input("A4out0", value=float(PAX["A4_out"][0]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_a40")
                    a41 = cols_out[1].number_input("A4out1", value=float(PAX["A4_out"][1]), step=50.0, format="%.1f", key=f"{title_key}_{axis_key}_a41")
                    PAX["A4_out"] = [float(a40), float(a41)]
                st.session_state.mapping_preset[title_key][axis_key] = PAX

            st.session_state.ext_use_a3 = st.checkbox("A3 사용", value=bool(st.session_state.get("ext_use_a3", False)), key="ext_use_a3_checkbox")
            st.session_state.ext_use_a4 = st.checkbox("A4 사용", value=bool(st.session_state.get("ext_use_a4", False)), key="ext_use_a4_checkbox")

            current_rz = float(st.session_state.get("rapid_rz", 0.0))
            if abs(current_rz - 0.0) < 1e-6: key_title = "0"
            elif abs(current_rz - 90.0) < 1e-6: key_title = "90"
            elif abs(current_rz + 90.0) < 1e-6: key_title = "-90"
            else: key_title = "0"

            st.markdown(f"---\n### Rz {key_title} 프리셋")
            edit_axis(key_title, "X"); edit_axis(key_title, "Y"); edit_axis(key_title, "Z")

            preset_json = json.dumps(st.session_state.mapping_preset, ensure_ascii=False, indent=2)
            st.download_button("매핑 프리셋 JSON 저장", preset_json, file_name="mapping_preset.json", mime="application/json", use_container_width=True)

        with st.sidebar.expander("싱귤러리티 회피", expanded=False):
            a4_enabled_now = bool(st.session_state.get("ext_use_a4", False))
            st.session_state.singularity_avoid_enable = st.checkbox("싱귤러리티 회피 사용", value=bool(st.session_state.get("singularity_avoid_enable", False)), disabled=not a4_enabled_now, help="A4 사용 시에만 적용됩니다.")
            st.session_state.singularity_z_trigger = st.number_input("싱귤러리티 발생 Z 높이 (mm)", value=float(st.session_state.get("singularity_z_trigger", 0.0)), step=10.0, format="%.3f", disabled=not (a4_enabled_now and st.session_state.singularity_avoid_enable))
            st.session_state.singularity_lift_z = st.number_input("강제 상승/하강 거리 (mm)", value=float(st.session_state.get("singularity_lift_z", 300.0)), step=10.0, format="%.3f", disabled=not (a4_enabled_now and st.session_state.singularity_avoid_enable))
            if not a4_enabled_now: st.info("A4 사용을 켜야 싱귤러리티 회피 옵션이 적용됩니다.")

        with st.sidebar.expander("시작/종료 홈 위치(대기점) 설정", expanded=False):
            st.session_state.rapid_use_custom_endpoints = st.checkbox(
                "시작/끝 이동점 추가 (슬라이싱 최대 63,998줄)",
                value=bool(st.session_state.get("rapid_use_custom_endpoints", False)),
                help="체크 시 맨 처음과 맨 끝에 지정한 안전 위치로 이동하는 코드가 1줄씩 추가됩니다."
            )
            if st.session_state.rapid_use_custom_endpoints:
                st.session_state.rapid_endpoints_auto_ext = st.checkbox(
                    "A1~A4 축 설정 자동 연동(권장)",
                    value=bool(st.session_state.get("rapid_endpoints_auto_ext", True)),
                    help="체크 시 입력한 X, Y, Z에 맞춰 앞서 설정한 A1~A4 매핑 규칙 및 등속 옵션을 동일하게 적용하여 축 값을 자동 계산합니다. 해제 시 A1~A4를 직접 수동 입력합니다."
                )

                st.markdown("---")
                st.markdown("#### 시작 위치 (Start)")
                st.session_state.rapid_start_x = st.number_input("START X (mm)", value=float(st.session_state.get("rapid_start_x", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_x")
                st.session_state.rapid_start_y = st.number_input("START Y (mm)", value=float(st.session_state.get("rapid_start_y", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_y")
                st.session_state.rapid_start_z = st.number_input("START Z (mm)", value=float(st.session_state.get("rapid_start_z", 200.0)), step=10.0, format="%.1f", key="ui_rapid_start_z")

                if not st.session_state.rapid_endpoints_auto_ext:
                    st.caption("시작 축 직접 입력")
                    st.session_state.rapid_start_a1 = st.number_input("START A1", value=float(st.session_state.get("rapid_start_a1", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_a1")
                    st.session_state.rapid_start_a2 = st.number_input("START A2", value=float(st.session_state.get("rapid_start_a2", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_a2")
                    st.session_state.rapid_start_a3 = st.number_input("START A3", value=float(st.session_state.get("rapid_start_a3", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_a3")
                    st.session_state.rapid_start_a4 = st.number_input("START A4", value=float(st.session_state.get("rapid_start_a4", 0.0)), step=10.0, format="%.1f", key="ui_rapid_start_a4")

                st.markdown("---")
                st.markdown("#### 종료 위치 (End)")
                st.session_state.rapid_end_x = st.number_input("END X (mm)", value=float(st.session_state.get("rapid_end_x", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_x")
                st.session_state.rapid_end_y = st.number_input("END Y (mm)", value=float(st.session_state.get("rapid_end_y", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_y")
                st.session_state.rapid_end_z = st.number_input("END Z (mm)", value=float(st.session_state.get("rapid_end_z", 200.0)), step=10.0, format="%.1f", key="ui_rapid_end_z")

                if not st.session_state.rapid_endpoints_auto_ext:
                    st.caption("종료 축 직접 입력")
                    st.session_state.rapid_end_a1 = st.number_input("END A1", value=float(st.session_state.get("rapid_end_a1", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_a1")
                    st.session_state.rapid_end_a2 = st.number_input("END A2", value=float(st.session_state.get("rapid_end_a2", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_a2")
                    st.session_state.rapid_end_a3 = st.number_input("END A3", value=float(st.session_state.get("rapid_end_a3", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_a3")
                    st.session_state.rapid_end_a4 = st.number_input("END A4", value=float(st.session_state.get("rapid_end_a4", 0.0)), step=10.0, format="%.1f", key="ui_rapid_end_a4")

        with st.sidebar.expander("노즐 각도 바닥면 추종 (Rx/Ry)", expanded=False):
            has_floor = st.session_state.get("floor_mesh") is not None
            st.session_state.rapid_floor_tilt_enable = st.checkbox(
                "바닥면 법선 기반 노즐 각도 자동 조정",
                value=bool(st.session_state.get("rapid_floor_tilt_enable", False)),
                disabled=not has_floor,
                key="ui_rapid_floor_tilt_enable",
            )
            st.session_state.rapid_floor_tilt_gain = st.slider(
                "각도 추종 비율 (0~100%)",
                min_value=0.0, max_value=1.0,
                value=float(st.session_state.get("rapid_floor_tilt_gain", 1.0)),
                step=0.05,
                disabled=not (has_floor and st.session_state.rapid_floor_tilt_enable),
                key="ui_rapid_floor_tilt_gain",
            )
            st.session_state.rapid_floor_max_tilt = st.number_input(
                "최대 허용 기울기 (±deg)",
                min_value=0.0, max_value=45.0,
                value=float(st.session_state.get("rapid_floor_max_tilt", 15.0)),
                step=1.0, format="%.1f",
                disabled=not (has_floor and st.session_state.rapid_floor_tilt_enable),
                key="ui_rapid_floor_max_tilt",
            )
            st.session_state.rapid_floor_smooth = st.number_input(
                "각도 스무딩 윈도우 (포인트 수)",
                min_value=1, max_value=31,
                value=int(st.session_state.get("rapid_floor_smooth", 3)),
                step=2,
                disabled=not (has_floor and st.session_state.rapid_floor_tilt_enable),
                key="ui_rapid_floor_smooth",
            )
            col_inv1, col_inv2 = st.columns(2)
            st.session_state.rapid_floor_inv_rx = col_inv1.checkbox(
                "Rx 부호 반전",
                value=bool(st.session_state.get("rapid_floor_inv_rx", False)),
                disabled=not (has_floor and st.session_state.rapid_floor_tilt_enable),
                key="ui_rapid_floor_inv_rx",
            )
            st.session_state.rapid_floor_inv_ry = col_inv2.checkbox(
                "Ry 부호 반전",
                value=bool(st.session_state.get("rapid_floor_inv_ry", False)),
                disabled=not (has_floor and st.session_state.rapid_floor_tilt_enable),
                key="ui_rapid_floor_inv_ry",
            )
            if not has_floor:
                st.info("먼저 '바닥면 STL 추종'에서 바닥면 STL을 불러오세요.")

        use_endpoints = bool(st.session_state.get("rapid_use_custom_endpoints", False))
        max_slice_limit = 63998 if use_endpoints else MAX_LINES

        gtxt = st.session_state.get("gcode_text")
        over = False
        if gtxt is not None:
            xyz_count = _extract_xyz_lines_count(gtxt)
            over = (xyz_count > max_slice_limit)

        split_chunk_lines = int(st.sidebar.number_input(
            "핑퐁 분할 줄 수 (.modx)", min_value=1000, max_value=64000,
            value=int(st.session_state.get("rapid_split_chunk", 50000)), step=1000
        ))
        st.session_state.rapid_split_chunk = split_chunk_lines
        save_rapid_clicked = st.sidebar.button("Rapid 변환", use_container_width=True, disabled=(st.session_state.mesh is None))
        if save_rapid_clicked:
            if gtxt is None:
                gtxt = _run_gcode_generation()
            if gtxt is not None:
                xyz_count = _extract_xyz_lines_count(gtxt)
                over = (xyz_count > max_slice_limit)
        if gtxt is not None and over:
            st.sidebar.info(f"G-code가 {max_slice_limit:,}줄을 초과합니다. (.modx 불가, 무제한 .csv 저장 가능)")
        if save_rapid_clicked and gtxt is not None:
            try:
                st_pt_dict = {
                    "x": float(st.session_state.get("rapid_start_x", 0.0)),
                    "y": float(st.session_state.get("rapid_start_y", 0.0)),
                    "z": float(st.session_state.get("rapid_start_z", 200.0)),
                    "a1": float(st.session_state.get("rapid_start_a1", 0.0)),
                    "a2": float(st.session_state.get("rapid_start_a2", 0.0)),
                    "a3": float(st.session_state.get("rapid_start_a3", 0.0)),
                    "a4": float(st.session_state.get("rapid_start_a4", 0.0)),
                }
                ed_pt_dict = {
                    "x": float(st.session_state.get("rapid_end_x", 0.0)),
                    "y": float(st.session_state.get("rapid_end_y", 0.0)),
                    "z": float(st.session_state.get("rapid_end_z", 200.0)),
                    "a1": float(st.session_state.get("rapid_end_a1", 0.0)),
                    "a2": float(st.session_state.get("rapid_end_a2", 0.0)),
                    "a3": float(st.session_state.get("rapid_end_a3", 0.0)),
                    "a4": float(st.session_state.get("rapid_end_a4", 0.0)),
                }
                st.session_state.rapid_csv_text = convert_gcode_to_rapid(
                    gtxt, rx=st.session_state.rapid_rx, ry=st.session_state.rapid_ry, rz=st.session_state.rapid_rz,
                    preset=st.session_state.mapping_preset, swap_a3_a4=False,
                    enable_a1_const=bool(st.session_state.ext_const_enable_a1), enable_a2_const=bool(st.session_state.ext_const_enable_a2),
                    enable_a3=bool(st.session_state.get("ext_use_a3", False)), enable_a4=bool(st.session_state.get("ext_use_a4", False)),
                    x_min=float(st.session_state.ext_const_xmin), x_max=float(st.session_state.ext_const_xmax),
                    a1_at_xmin=float(st.session_state.ext_const_a1_at_xmin), a1_at_xmax=float(st.session_state.ext_const_a1_at_xmax),
                    y_min=float(st.session_state.ext_const_ymin), y_max=float(st.session_state.ext_const_ymax),
                    a2_at_ymin=float(st.session_state.ext_const_a2_at_ymin), a2_at_ymax=float(st.session_state.ext_const_a2_at_ymax),
                    speed_mm_s=float(feed_mm_s), boundary_eps_mm=float(st.session_state.ext_const_eps_mm),
                    apply_print_only=bool(st.session_state.ext_const_apply_print_only), travel_interp=bool(st.session_state.ext_const_travel_interp),
                    singularity_avoid=bool(st.session_state.get("singularity_avoid_enable", False)),
                    singularity_z_trigger=float(st.session_state.get("singularity_z_trigger", 0.0)),
                    singularity_lift_z=float(st.session_state.get("singularity_lift_z", 300.0)),
                    use_custom_endpoints=use_endpoints,
                    start_pt=st_pt_dict,
                    end_pt=ed_pt_dict,
                    auto_ext=bool(st.session_state.get("rapid_endpoints_auto_ext", True)),
                    floor_mesh=st.session_state.get("floor_mesh"),
                    enable_floor_tilt=bool(st.session_state.get("rapid_floor_tilt_enable", False)),
                    floor_tilt_gain=float(st.session_state.get("rapid_floor_tilt_gain", 1.0)),
                    floor_max_tilt_deg=float(st.session_state.get("rapid_floor_max_tilt", 15.0)),
                    floor_invert_rx=bool(st.session_state.get("rapid_floor_inv_rx", False)),
                    floor_invert_ry=bool(st.session_state.get("rapid_floor_inv_ry", False)),
                    floor_smooth_window=int(st.session_state.get("rapid_floor_smooth", 3)),
                    floor_conform_mode=(
                        str(st.session_state.get("floor_conform_mode", "vertical"))
                        if (bool(st.session_state.get("enable_floor_conform", False)) and bool(st.session_state.get("floor_applied_flag", False)))
                        else "vertical"
                    ),
                    flatten_z_floor_ref=float((st.session_state.get("floor_flatten_meta") or {}).get("z_floor_ref", 0.0)),
                    flatten_layer_count=int((st.session_state.get("floor_flatten_meta") or {}).get("n_layers", 1)),
                    flatten_layer_height_mm=float((st.session_state.get("floor_flatten_meta") or {}).get("layer_height_mm", z_int)),
                                    unlimited_csv=True,
                )
                if not over:
                    st.session_state.rapid_text = convert_gcode_to_rapid(
                    gtxt, rx=st.session_state.rapid_rx, ry=st.session_state.rapid_ry, rz=st.session_state.rapid_rz,
                    preset=st.session_state.mapping_preset, swap_a3_a4=False,
                    enable_a1_const=bool(st.session_state.ext_const_enable_a1), enable_a2_const=bool(st.session_state.ext_const_enable_a2),
                    enable_a3=bool(st.session_state.get("ext_use_a3", False)), enable_a4=bool(st.session_state.get("ext_use_a4", False)),
                    x_min=float(st.session_state.ext_const_xmin), x_max=float(st.session_state.ext_const_xmax),
                    a1_at_xmin=float(st.session_state.ext_const_a1_at_xmin), a1_at_xmax=float(st.session_state.ext_const_a1_at_xmax),
                    y_min=float(st.session_state.ext_const_ymin), y_max=float(st.session_state.ext_const_ymax),
                    a2_at_ymin=float(st.session_state.ext_const_a2_at_ymin), a2_at_ymax=float(st.session_state.ext_const_a2_at_ymax),
                    speed_mm_s=float(feed_mm_s), boundary_eps_mm=float(st.session_state.ext_const_eps_mm),
                    apply_print_only=bool(st.session_state.ext_const_apply_print_only), travel_interp=bool(st.session_state.ext_const_travel_interp),
                    singularity_avoid=bool(st.session_state.get("singularity_avoid_enable", False)),
                    singularity_z_trigger=float(st.session_state.get("singularity_z_trigger", 0.0)),
                    singularity_lift_z=float(st.session_state.get("singularity_lift_z", 300.0)),
                    use_custom_endpoints=use_endpoints,
                    start_pt=st_pt_dict,
                    end_pt=ed_pt_dict,
                    auto_ext=bool(st.session_state.get("rapid_endpoints_auto_ext", True)),
                    floor_mesh=st.session_state.get("floor_mesh"),
                    enable_floor_tilt=bool(st.session_state.get("rapid_floor_tilt_enable", False)),
                    floor_tilt_gain=float(st.session_state.get("rapid_floor_tilt_gain", 1.0)),
                    floor_max_tilt_deg=float(st.session_state.get("rapid_floor_max_tilt", 15.0)),
                    floor_invert_rx=bool(st.session_state.get("rapid_floor_inv_rx", False)),
                    floor_invert_ry=bool(st.session_state.get("rapid_floor_inv_ry", False)),
                    floor_smooth_window=int(st.session_state.get("rapid_floor_smooth", 3)),
                    floor_conform_mode=(
                        str(st.session_state.get("floor_conform_mode", "vertical"))
                        if (bool(st.session_state.get("enable_floor_conform", False)) and bool(st.session_state.get("floor_applied_flag", False)))
                        else "vertical"
                    ),
                    flatten_z_floor_ref=float((st.session_state.get("floor_flatten_meta") or {}).get("z_floor_ref", 0.0)),
                    flatten_layer_count=int((st.session_state.get("floor_flatten_meta") or {}).get("n_layers", 1)),
                    flatten_layer_height_mm=float((st.session_state.get("floor_flatten_meta") or {}).get("layer_height_mm", z_int)),
                                    unlimited_csv=False,
                )
                    _all_lines_s = convert_gcode_to_rapid(
                        gtxt, rx=st.session_state.rapid_rx, ry=st.session_state.rapid_ry, rz=st.session_state.rapid_rz,
                        preset=st.session_state.mapping_preset, swap_a3_a4=False,
                        enable_a1_const=bool(st.session_state.ext_const_enable_a1), enable_a2_const=bool(st.session_state.ext_const_enable_a2),
                        enable_a3=bool(st.session_state.get("ext_use_a3", False)), enable_a4=bool(st.session_state.get("ext_use_a4", False)),
                        x_min=float(st.session_state.ext_const_xmin), x_max=float(st.session_state.ext_const_xmax),
                        a1_at_xmin=float(st.session_state.ext_const_a1_at_xmin), a1_at_xmax=float(st.session_state.ext_const_a1_at_xmax),
                        y_min=float(st.session_state.ext_const_ymin), y_max=float(st.session_state.ext_const_ymax),
                        a2_at_ymin=float(st.session_state.ext_const_a2_at_ymin), a2_at_ymax=float(st.session_state.ext_const_a2_at_ymax),
                        speed_mm_s=float(feed_mm_s), boundary_eps_mm=float(st.session_state.ext_const_eps_mm),
                        apply_print_only=bool(st.session_state.ext_const_apply_print_only), travel_interp=bool(st.session_state.ext_const_travel_interp),
                        singularity_avoid=bool(st.session_state.get("singularity_avoid_enable", False)),
                        singularity_z_trigger=float(st.session_state.get("singularity_z_trigger", 0.0)),
                        singularity_lift_z=float(st.session_state.get("singularity_lift_z", 300.0)),
                        use_custom_endpoints=use_endpoints,
                        start_pt=st_pt_dict, end_pt=ed_pt_dict,
                        auto_ext=bool(st.session_state.get("rapid_endpoints_auto_ext", True)),
                        floor_mesh=st.session_state.get("floor_mesh"),
                        enable_floor_tilt=bool(st.session_state.get("rapid_floor_tilt_enable", False)),
                        floor_tilt_gain=float(st.session_state.get("rapid_floor_tilt_gain", 1.0)),
                        floor_max_tilt_deg=float(st.session_state.get("rapid_floor_max_tilt", 15.0)),
                        floor_invert_rx=bool(st.session_state.get("rapid_floor_inv_rx", False)),
                        floor_invert_ry=bool(st.session_state.get("rapid_floor_inv_ry", False)),
                        floor_smooth_window=int(st.session_state.get("rapid_floor_smooth", 3)),
                        floor_conform_mode=(
                            str(st.session_state.get("floor_conform_mode", "vertical"))
                            if (bool(st.session_state.get("enable_floor_conform", False)) and bool(st.session_state.get("floor_applied_flag", False)))
                            else "vertical"
                        ),
                        flatten_z_floor_ref=float((st.session_state.get("floor_flatten_meta") or {}).get("z_floor_ref", 0.0)),
                        flatten_layer_count=int((st.session_state.get("floor_flatten_meta") or {}).get("n_layers", 1)),
                        flatten_layer_height_mm=float((st.session_state.get("floor_flatten_meta") or {}).get("layer_height_mm", z_int)),
                        return_raw_lines=True,
                    )
                    _base_s = st.session_state.get("base_name", "output")
                    _zb_s, _np_s = _build_split_modx_zip(_all_lines_s, _base_s, chunk_size=int(st.session_state.get('rapid_split_chunk', 50000)))
                    st.session_state.rapid_zip_bytes = _zb_s
                    st.session_state.rapid_zip_parts = _np_s
                    st.sidebar.success(f"Rapid(*.MODX / 핑퐁 .ZIP / *.CSV) 변환 완료 (Rz={st.session_state.rapid_rz:.2f}°)")
                else:
                    st.session_state.rapid_text = None
                    _all_lines = convert_gcode_to_rapid(
                    gtxt, rx=st.session_state.rapid_rx, ry=st.session_state.rapid_ry, rz=st.session_state.rapid_rz,
                    preset=st.session_state.mapping_preset, swap_a3_a4=False,
                    enable_a1_const=bool(st.session_state.ext_const_enable_a1), enable_a2_const=bool(st.session_state.ext_const_enable_a2),
                    enable_a3=bool(st.session_state.get("ext_use_a3", False)), enable_a4=bool(st.session_state.get("ext_use_a4", False)),
                    x_min=float(st.session_state.ext_const_xmin), x_max=float(st.session_state.ext_const_xmax),
                    a1_at_xmin=float(st.session_state.ext_const_a1_at_xmin), a1_at_xmax=float(st.session_state.ext_const_a1_at_xmax),
                    y_min=float(st.session_state.ext_const_ymin), y_max=float(st.session_state.ext_const_ymax),
                    a2_at_ymin=float(st.session_state.ext_const_a2_at_ymin), a2_at_ymax=float(st.session_state.ext_const_a2_at_ymax),
                    speed_mm_s=float(feed_mm_s), boundary_eps_mm=float(st.session_state.ext_const_eps_mm),
                    apply_print_only=bool(st.session_state.ext_const_apply_print_only), travel_interp=bool(st.session_state.ext_const_travel_interp),
                    singularity_avoid=bool(st.session_state.get("singularity_avoid_enable", False)),
                    singularity_z_trigger=float(st.session_state.get("singularity_z_trigger", 0.0)),
                    singularity_lift_z=float(st.session_state.get("singularity_lift_z", 300.0)),
                    use_custom_endpoints=use_endpoints,
                    start_pt=st_pt_dict,
                    end_pt=ed_pt_dict,
                    auto_ext=bool(st.session_state.get("rapid_endpoints_auto_ext", True)),
                    floor_mesh=st.session_state.get("floor_mesh"),
                    enable_floor_tilt=bool(st.session_state.get("rapid_floor_tilt_enable", False)),
                    floor_tilt_gain=float(st.session_state.get("rapid_floor_tilt_gain", 1.0)),
                    floor_max_tilt_deg=float(st.session_state.get("rapid_floor_max_tilt", 15.0)),
                    floor_invert_rx=bool(st.session_state.get("rapid_floor_inv_rx", False)),
                    floor_invert_ry=bool(st.session_state.get("rapid_floor_inv_ry", False)),
                    floor_smooth_window=int(st.session_state.get("rapid_floor_smooth", 3)),
                    floor_conform_mode=(
                        str(st.session_state.get("floor_conform_mode", "vertical"))
                        if (bool(st.session_state.get("enable_floor_conform", False)) and bool(st.session_state.get("floor_applied_flag", False)))
                        else "vertical"
                    ),
                    flatten_z_floor_ref=float((st.session_state.get("floor_flatten_meta") or {}).get("z_floor_ref", 0.0)),
                    flatten_layer_count=int((st.session_state.get("floor_flatten_meta") or {}).get("n_layers", 1)),
                    flatten_layer_height_mm=float((st.session_state.get("floor_flatten_meta") or {}).get("layer_height_mm", z_int)),
                                    return_raw_lines=True,
                )
                    _base_z = st.session_state.get("base_name", "output")
                    _zbytes, _nparts = _build_split_modx_zip(_all_lines, _base_z, chunk_size=int(st.session_state.get('rapid_split_chunk', 50000)))
                    st.session_state.rapid_zip_bytes = _zbytes
                    st.session_state.rapid_zip_parts = _nparts
                    st.sidebar.success(f"Rapid 분할 ZIP({_nparts}개 .modx) + 무제한 CSV 변환 완료 (Rz={st.session_state.rapid_rz:.2f}°)")
            except ValueError as e:
                st.session_state.rapid_text = None
                st.sidebar.warning(str(e), icon="⚠️")

        if st.session_state.get("rapid_text") or st.session_state.get("rapid_zip_bytes") or st.session_state.get("rapid_csv_text"):
            base = st.session_state.get("base_name", "output")
            if st.session_state.get("rapid_text"):
                st.sidebar.download_button("Rapid 저장 (.modx)", st.session_state.rapid_text, file_name=f"{base}.modx", mime="text/plain", use_container_width=True)
            if st.session_state.get("rapid_zip_bytes"):
                _np = st.session_state.get("rapid_zip_parts", 1)
                st.sidebar.download_button(f"Rapid 핑퐁 분할 저장 (.zip / {_np}개, {int(st.session_state.get('rapid_split_chunk', 50000)):,}줄 단위)", st.session_state.rapid_zip_bytes, file_name=f"{base}_split_modx.zip", mime="application/zip", use_container_width=True)
            if st.session_state.get("rapid_csv_text"):
                st.sidebar.download_button("Rapid 저장 (.csv / 10컬럼 무제한)", st.session_state.rapid_csv_text, file_name=f"{base}.csv", mime="text/csv", use_container_width=True)

# =========================
# Layout (Center + Right)
# =========================
center_col, right_col = st.columns([14, 3], gap="large")

segments = None
total_segments = 0
if st.session_state.get("paths_items") is not None:
    segments = items_to_segments(st.session_state.paths_items, e_on=e_on)
    total_segments = len(segments)

with right_col:
    st.markdown("<div class='right-panel'>", unsafe_allow_html=True)
    if st.session_state.get("ui_banner"): st.success(st.session_state.ui_banner)

    st.subheader("보기 옵션")
    apply_offsets = st.checkbox("레이어 폭 적용", value=bool(st.session_state.get("apply_offsets_flag", False)), help="트림/레이어 폭(mm)을 W로 사용하여 중심 경로와 좌/우 오프셋을 표시합니다.", disabled=(segments is None))
    st.session_state.apply_offsets_flag = bool(apply_offsets)

    include_z_climb = st.checkbox("Z 상승 오프셋 포함", value=True, help="Z가 변하는 travel 구간에도 오프셋을 표시합니다.", disabled=(segments is None or not apply_offsets))
    emphasize_caps = st.checkbox("캡 강조", value=False, help="시작/끝 반원 캡을 빨강/굵은 선으로 강조합니다.", disabled=(segments is None or not apply_offsets))

    if e_on:
        show_dotted = st.checkbox("비출력 이동 경로를 점선으로 표시", value=True, disabled=(segments is None))
        travel_mode = "dotted" if show_dotted else "hidden"
    else:
        st.checkbox("비출력 이동 경로를 점선으로 표시", value=False, disabled=True, help="E 값 삽입 OFF이면 비출력 이동 경로는 실선으로 표기")
        travel_mode = "solid"
    prev_mode = st.session_state.get("paths_travel_mode", "solid")
    st.session_state.paths_travel_mode = travel_mode

    dims_placeholder = st.empty()
    st.markdown("---")

    if segments is None or total_segments == 0:
        st.info("슬라이싱 후 진행 슬라이더가 나타납니다.")
    else:

        default_val = int(clamp(st.session_state.paths_scrub, 0, total_segments))

        # --- [수정] 슬라이더 및 입력창의 기존 값이 변경된 total_segments를 초과하지 않도록 강제 교정 ---
        if st.session_state.get("paths_scrub_slider", 0) > total_segments:
            st.session_state.paths_scrub_slider = total_segments
        if st.session_state.get("paths_scrub_input", 0) > total_segments:
            st.session_state.paths_scrub_input = total_segments
        if st.session_state.get("paths_scrub", 0) > total_segments:
            st.session_state.paths_scrub = total_segments
        # -----------------------------------------------------------------------------------

        if "paths_scrub_slider_initialized" not in st.session_state:

            st.session_state.paths_scrub_slider = default_val
            st.session_state.paths_scrub_slider_initialized = True
        if "paths_scrub_input_initialized" not in st.session_state:
            st.session_state.paths_scrub_input = default_val
            st.session_state.paths_scrub_input_initialized = True

        st.slider("진행(세그먼트)", 0, int(total_segments), key="paths_scrub_slider", step=1, help="해당 세그먼트까지 누적 표시", on_change=_sync_scrub_from_slider)
        st.number_input("행 번호", min_value=0, max_value=int(total_segments), key="paths_scrub_input", step=1, help="표시할 최종 세그먼트(행) 번호", on_change=_sync_scrub_from_input, args=(int(total_segments),))

        target = int(clamp(st.session_state.get("paths_scrub", default_val), 0, total_segments))

        layer_z_values = _collect_layer_z_values(segments)
        max_layer_no = len(layer_z_values)
        view_selected_layers_only = st.checkbox("선택 레이어만 보기", value=st.session_state.get("view_selected_layers_only", False), help="선택한 레이어 범위만 3D 경로에 표시합니다.")
        st.caption(f"총 레이어 수: {max_layer_no}")
        st.session_state["view_selected_layers_only"] = bool(view_selected_layers_only)
        if max_layer_no > 0:
            default_layer_start = int(clamp(st.session_state.get("layer_view_start", 1), 1, max_layer_no))
            default_layer_end = int(clamp(st.session_state.get("layer_view_end", default_layer_start), default_layer_start, max_layer_no))
            if "layer_view_start_input" not in st.session_state:
                st.session_state["layer_view_start_input"] = default_layer_start
            if "layer_view_end_input" not in st.session_state:
                st.session_state["layer_view_end_input"] = default_layer_end
            c_layer1, c_layer2 = st.columns(2)
            with c_layer1:
                st.number_input("시작 레이어", min_value=1, max_value=max_layer_no, key="layer_view_start_input", step=1, on_change=_sync_layer_inputs, args=(int(max_layer_no),))
            with c_layer2:
                st.number_input("끝 레이어", min_value=1, max_value=max_layer_no, key="layer_view_end_input", step=1, on_change=_sync_layer_inputs, args=(int(max_layer_no),))
            layer_view_start = int(clamp(st.session_state.get("layer_view_start_input", default_layer_start), 1, max_layer_no))
            layer_view_end = int(clamp(st.session_state.get("layer_view_end_input", layer_view_start), layer_view_start, max_layer_no))
            st.session_state["layer_view_start"] = layer_view_start
            st.session_state["layer_view_end"] = layer_view_end
            st.caption(f"레이어 범위: {layer_view_start} ~ {layer_view_end}")
        else:
            st.session_state["layer_view_start"] = 1
            st.session_state["layer_view_end"] = 1
            st.caption("레이어 범위: -")

    st.markdown("</div>", unsafe_allow_html=True)

# ---- 계산/버퍼 구성 ----
if segments is not None and total_segments > 0:
    target = int(clamp(st.session_state.paths_scrub, 0, total_segments))
    DRAW_LIMIT = 150000
    draw_stride = 1
    selected_only = bool(st.session_state.get("view_selected_layers_only", False))
    layer_view_start = int(st.session_state.get("layer_view_start", 1))
    layer_view_end = int(st.session_state.get("layer_view_end", layer_view_start))

    if selected_only:
        visible_segments = _filter_segments_by_layer_range(segments, layer_view_start, layer_view_end)
        _build_buffers_from_segments_subset(visible_segments, travel_mode=st.session_state.paths_travel_mode)
        st.session_state.paths_scrub = target
        if bool(st.session_state.get("apply_offsets_flag", False)):
            half_w = float(trim_dist) * 0.5
            compute_offsets_into_buffers(visible_segments, len(visible_segments), half_w, include_travel_climb=bool(include_z_climb), climb_z_thresh=1e-9)
            st.session_state.paths_anim_buf["caps"] = {"x": [], "y": [], "z": []}
            add_global_endcaps_into_buffers(visible_segments, len(visible_segments), half_width=half_w, samples=32, store_caps=bool(emphasize_caps))
        if visible_segments:
            total_len = sum(float(np.linalg.norm(p2[:2] - p1[:2])) for (p1, p2, is_travel, is_extruding) in visible_segments if is_extruding)
            st.markdown(f"**선택 레이어 총 길이:** {total_len/1000:.3f} m")
    else:
        built = st.session_state.paths_anim_buf["built_upto"]
        prev_stride = st.session_state.paths_anim_buf.get("stride", 1)
        mode_changed = (prev_mode != st.session_state.paths_travel_mode)

        if mode_changed or (draw_stride != prev_stride) or (target < built): rebuild_buffers_to(segments, target, stride=draw_stride)
        elif target > built: append_segments_to_buffers(segments, built, target, stride=draw_stride)

        st.session_state.paths_scrub = target

        if bool(st.session_state.get("apply_offsets_flag", False)):
            half_w = float(trim_dist) * 0.5
            compute_offsets_into_buffers(segments, target, half_w, include_travel_climb=bool(include_z_climb), climb_z_thresh=1e-9)
            st.session_state.paths_anim_buf["caps"] = {"x": [], "y": [], "z": []}
            add_global_endcaps_into_buffers(segments, target, half_width=half_w, samples=32, store_caps=bool(emphasize_caps))

        if segments is not None and target > 0:
            total_len = sum([float(np.linalg.norm(p2[:2] - p1[:2])) for i, (p1, p2, is_travel, is_extruding) in enumerate(segments[:target]) if is_extruding])
            st.markdown(f"**누적 레이어 총 길이:** {total_len/1000:.3f} m")
else:
    if "paths_anim_buf" in st.session_state:
        st.session_state.paths_anim_buf["off_l"] = {"x": [], "y": [], "z": []}
        st.session_state.paths_anim_buf["off_r"] = {"x": [], "y": [], "z": []}
        st.session_state.paths_anim_buf["caps"]  = {"x": [], "y": [], "z": []}

# ---- 중앙: 뷰 전환 ----
with center_col:
    st.markdown('<div class="left-panel-scroll center-panel-scroll">', unsafe_allow_html=True)
    st.markdown("""
    <style>
    .view-switch-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 3rem;
        align-items: stretch;
        width: 100%;
        margin-bottom: 0.18rem;
    }
    .view-switch-item {
        min-width: 0;
        display: flex;
        align-items: stretch;
    }
    .view-switch-item.view-switch-item-wide {
        flex: 1.3 1 0;
    }
    .view-switch-item.view-switch-item-normal {
        flex: 1 1 0;
    }
    .view-switch-item div[data-testid="stButton"] {
        width: 100%;
    }
    .view-switch-item div[data-testid="stButton"] > button {
        white-space: normal !important;
        word-break: normal !important;
        overflow-wrap: anywhere !important;
        min-height: 2.75rem;
        height: 100% !important;
        padding: 0.45rem 0.9rem !important;
        line-height: 1.2 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100%;
        box-sizing: border-box !important;
    }
    .view-switch-item button p {
        white-space: normal !important;
        word-break: normal !important;
        overflow-wrap: anywhere !important;
        margin: 0 !important;
        line-height: 1.2 !important;
        text-align: center !important;
    }
    </style>
    """, unsafe_allow_html=True)
    current_view = st.session_state.get("main_view", "슬라이싱 경로 (3D)")
    sw1, sw2, sw3, sw4, _swsp = st.columns([1.3, 1.0, 1.0, 1.15, 3.05], gap="small")
    with sw1:
        st.markdown('<div class="view-switch-item view-switch-item-wide">', unsafe_allow_html=True)
        if st.button("슬라이싱 경로 (3D)", key="view_btn_path", use_container_width=True):
            st.session_state.main_view = "슬라이싱 경로 (3D)"
        st.markdown('</div>', unsafe_allow_html=True)
    with sw2:
        st.markdown('<div class="view-switch-item view-switch-item-normal">', unsafe_allow_html=True)
        if st.button("STL 미리보기", key="view_btn_stl", use_container_width=True):
            st.session_state.main_view = "STL 미리보기"
        st.markdown('</div>', unsafe_allow_html=True)
    with sw3:
        st.markdown('<div class="view-switch-item view-switch-item-normal">', unsafe_allow_html=True)
        if st.button("G-code 뷰어", key="view_btn_gcode", use_container_width=True):
            st.session_state.main_view = "G-code 뷰어"
        st.markdown('</div>', unsafe_allow_html=True)
    with sw4:
        st.markdown('<div class="view-switch-item view-switch-item-normal">', unsafe_allow_html=True)
        if st.button("거푸집 대입", key="view_btn_formwork", use_container_width=True):
            st.session_state.main_view = "거푸집 대입"
        st.markdown('</div>', unsafe_allow_html=True)

    current_view = st.session_state.get("main_view", "슬라이싱 경로 (3D)")

    if current_view == "슬라이싱 경로 (3D)":
        if segments is not None and total_segments > 0:
            if "paths_base_fig" not in st.session_state:
                st.session_state.paths_base_fig = make_base_fig(height=820)
            fig = st.session_state.paths_base_fig
            segments_hover_src = visible_segments if bool(st.session_state.get("view_selected_layers_only", False)) else segments[:int(clamp(st.session_state.paths_scrub, 0, total_segments))]
            update_fig_with_buffers(fig, show_offsets=bool(st.session_state.get("apply_offsets_flag", False)), show_caps=bool(emphasize_caps), segments_for_hover=segments_hover_src)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            tm = st.session_state.paths_travel_mode
            if not e_on:
                travel_lbl = "비출력 이동: 실선 (E 값 삽입 OFF)"
            else:
                travel_lbl = "비출력 이동: 점선" if tm == "dotted" else ("비출력 이동: 숨김" if tm == "hidden" else "비출력 이동: 실선")
            st.caption(
                f"세그먼트 총 {total_segments:,} | 현재 {st.session_state.paths_scrub:,}"
                + (f" | 오프셋: ON (W/2 = {float(trim_dist)*0.5:.2f} mm)" if st.session_state.get('apply_offsets_flag', False) else "")
                + (" | 캡 강조" if (st.session_state.get('apply_offsets_flag', False) and emphasize_caps) else "")
                + (f" | {travel_lbl}")
                + (f" | 표시 간격: ×{st.session_state.paths_anim_buf.get('stride',1)}" if st.session_state.paths_anim_buf.get('stride',1) > 1 else "")
            )
        else:
            st.info("슬라이싱 결과가 없으면 경로가 표시되지 않습니다.")

    elif current_view == "STL 미리보기":
        if st.session_state.mesh is not None:
            st.plotly_chart(plot_trimesh(st.session_state.mesh, height=820), use_container_width=True, key="stl_chart", config={"displayModeBar": False})
        else:
            st.info("STL 업로드 후 미리보기가 표시됩니다.")

    elif current_view == "G-code 뷰어":
        if st.session_state.gcode_text:
            st.text_area("G-code", st.session_state.gcode_text, height=820)
        else:
            st.info("G-code 생성 후 표시됩니다.")
    elif current_view == "거푸집 대입":
        fw_raw = st.session_state.get("formwork_mesh_raw")
        fw_z_polys_raw = st.session_state.get("formwork_z_polys_raw")
        buf_fw = st.session_state.get("paths_anim_buf", {})

        fc1, fc2, fc3, fc4, fc5 = st.columns(5)
        st.session_state.formwork_dx = fc1.number_input("X 이동(mm)", value=float(st.session_state.formwork_dx), step=10.0, format="%.2f", key="pv_fw_dx")
        st.session_state.formwork_dy = fc2.number_input("Y 이동(mm)", value=float(st.session_state.formwork_dy), step=10.0, format="%.2f", key="pv_fw_dy")
        st.session_state.formwork_dz = fc3.number_input("Z 이동(mm)", value=float(st.session_state.formwork_dz), step=5.0, format="%.2f", key="pv_fw_dz")
        st.session_state.formwork_rz = fc4.number_input("Z 회전(deg)", value=float(st.session_state.formwork_rz), step=1.0, format="%.2f", key="pv_fw_rz")
        st.session_state.formwork_opacity = fc5.slider("투명도", 0.1, 1.0, float(st.session_state.formwork_opacity), 0.05, key="pv_fw_op")

        ba1, ba2, ba3, ba4 = st.columns([1.2, 1.0, 1.2, 1.4])
        if ba1.button("경로 중심에 자동 정렬", use_container_width=True, disabled=(fw_raw is None), key="btn_fw_snap_path"):
            xs = [v for v in buf_fw.get("solid", {}).get("x", []) if v is not None]
            ys = [v for v in buf_fw.get("solid", {}).get("y", []) if v is not None]
            zs = [v for v in buf_fw.get("solid", {}).get("z", []) if v is not None]
            if xs and ys and zs:
                fb = np.asarray(fw_raw.bounds, dtype=float)
                st.session_state.formwork_dx = float(0.5 * (min(xs) + max(xs)) - 0.5 * (fb[0, 0] + fb[1, 0]))
                st.session_state.formwork_dy = float(0.5 * (min(ys) + max(ys)) - 0.5 * (fb[0, 1] + fb[1, 1]))
                st.session_state.formwork_dz = float(min(zs) - fb[0, 2])
                st.rerun()
        if ba2.button("위치/회전 초기화", use_container_width=True, disabled=(fw_raw is None), key="btn_fw_reset"):
            for _k in ("formwork_dx", "formwork_dy", "formwork_dz", "formwork_rz"):
                st.session_state[_k] = 0.0
            st.rerun()
        st.session_state.formwork_show_model = ba3.checkbox("원본 모델 함께 표시", value=bool(st.session_state.formwork_show_model), key="pv_fw_show_model")

        fw_tr = None
        split_parts = None
        cut_planes = {}
        if fw_raw is not None:
            dx_v = float(st.session_state.formwork_dx)
            dy_v = float(st.session_state.formwork_dy)
            dz_v = float(st.session_state.formwork_dz)
            rz_v = float(st.session_state.formwork_rz)
            fw_tr = _apply_translation_to_mesh(_apply_rotation_about_centroid(fw_raw, rz_deg=rz_v), dx=dx_v, dy=dy_v, dz=dz_v)

            ba4.download_button(label="현재 위치 거푸집 STL 저장", data=trimesh.exchange.stl.export_stl(fw_tr),
                                file_name=f"{Path(st.session_state.get('formwork_stl_name') or 'inner_formwork.stl').stem}_placed.stl",
                                mime="model/stl", use_container_width=True, key="btn_dl_formwork_placed")

            fb_tr = np.asarray(fw_tr.bounds, dtype=float)
            fext = np.asarray(fw_tr.extents, dtype=float)
            with st.expander(f"거푸집 분할 절단 (FDM 베드용) — 현재 크기: X {fext[0]:.1f} × Y {fext[1]:.1f} × Z {fext[2]:.1f} mm", expanded=True):
                sc1, sc2, sc3 = st.columns(3)
                en_x = sc1.checkbox("X축 절단", value=bool(st.session_state.fw_split_enable_x), key="ui_fw_en_x")
                st.session_state.fw_split_enable_x = en_x
                def_x = float(0.5 * (fb_tr[0, 0] + fb_tr[1, 0])) if st.session_state.fw_split_val_x is None else float(st.session_state.fw_split_val_x)
                cut_x_val = sc1.number_input(f"X 절단 위치 ({fb_tr[0,0]:.1f}~{fb_tr[1,0]:.1f}mm)", value=def_x, step=5.0, format="%.1f", disabled=not en_x, key="ui_fw_cut_x")
                st.session_state.fw_split_val_x = float(cut_x_val)

                en_y = sc2.checkbox("Y축 절단", value=bool(st.session_state.fw_split_enable_y), key="ui_fw_en_y")
                st.session_state.fw_split_enable_y = en_y
                def_y = float(0.5 * (fb_tr[0, 1] + fb_tr[1, 1])) if st.session_state.fw_split_val_y is None else float(st.session_state.fw_split_val_y)
                cut_y_val = sc2.number_input(f"Y 절단 위치 ({fb_tr[0,1]:.1f}~{fb_tr[1,1]:.1f}mm)", value=def_y, step=5.0, format="%.1f", disabled=not en_y, key="ui_fw_cut_y")
                st.session_state.fw_split_val_y = float(cut_y_val)

                en_z = sc3.checkbox("Z축(높이) 절단", value=bool(st.session_state.fw_split_enable_z), key="ui_fw_en_z")
                st.session_state.fw_split_enable_z = en_z
                def_z = float(min(fb_tr[0, 2] + 200.0, 0.5 * (fb_tr[0, 2] + fb_tr[1, 2]))) if st.session_state.fw_split_val_z is None else float(st.session_state.fw_split_val_z)
                cut_z_val = sc3.number_input(f"Z 절단 위치 ({fb_tr[0,2]:.1f}~{fb_tr[1,2]:.1f}mm)", value=def_z, step=5.0, format="%.1f", disabled=not en_z, key="ui_fw_cut_z")
                st.session_state.fw_split_val_z = float(cut_z_val)

                vc1, vc2 = st.columns([2.0, 1.0])
                st.session_state.fw_split_explode_mm = vc1.slider("단면 확인용 분리 간격 (미리보기 전용, mm)", 0.0, 60.0, float(st.session_state.fw_split_explode_mm), 2.0, disabled=not (en_x or en_y or en_z), key="ui_fw_explode")
                st.session_state.fw_split_show_planes = vc2.checkbox("절단면 평면 표시", value=bool(st.session_state.fw_split_show_planes), disabled=not (en_x or en_y or en_z), key="ui_fw_show_planes")

                if en_x or en_y or en_z:
                    cx = float(cut_x_val) if en_x else None
                    cy = float(cut_y_val) if en_y else None
                    cz = float(cut_z_val) if en_z else None
                    if st.session_state.fw_split_show_planes:
                        cut_planes = {"x": cx, "y": cy, "z": cz}
                    try:
                        if fw_z_polys_raw is not None:
                            c_raw = np.asarray(fw_raw.bounding_box.centroid, dtype=float)
                            zp_tr = _transform_z_polys(fw_z_polys_raw, c_raw[:2], rz_v, dx_v, dy_v, dz_v)
                            split_parts = split_formwork_from_layers(
                                zp_tr,
                                cut_x=cx, cut_y=cy, cut_z=cz,
                                solid_fill=bool(st.session_state.get("fw_solid_fill", True)),
                                shell_thickness_mm=float(st.session_state.get("fw_shell_thickness_mm", 15.0)),
                                include_bottom=bool(st.session_state.get("fw_include_bottom", True)),
                                include_top=bool(st.session_state.get("fw_include_top", True)),
                                n_samples=256,
                            )
                        else:
                            st.warning("외부에서 불러온 STL은 분할 시 '내부 거푸집 STL 자동 생성'으로 생성한 모델을 사용해 주세요.")
                        stem_fw = Path(st.session_state.get("formwork_stl_name") or "inner_formwork.stl").stem
                        if split_parts:
                            import io as _io, zipfile as _zipfile
                            zip_buf = _io.BytesIO()
                            with _zipfile.ZipFile(zip_buf, "w", _zipfile.ZIP_DEFLATED) as zf:
                                for idx_p, (lbl_p, pm_p) in enumerate(split_parts, 1):
                                    zf.writestr(f"{stem_fw}_part{idx_p}_{lbl_p}.stl", trimesh.exchange.stl.export_stl(pm_p))
                            st.download_button(label=f"분할 STL 전체 다운로드 ({len(split_parts)}개, ZIP)", data=zip_buf.getvalue(),
                                               file_name=f"{stem_fw}_split_{len(split_parts)}parts.zip", mime="application/zip",
                                               use_container_width=True, key="btn_dl_fw_split_zip")
                            dl_cols = st.columns(min(len(split_parts), 4))
                            for idx_p, (lbl_p, pm_p) in enumerate(split_parts):
                                pe = np.asarray(pm_p.extents, dtype=float)
                                dl_cols[idx_p % len(dl_cols)].download_button(
                                    label=f"분할 {idx_p + 1} ({lbl_p}) | {pe[0]:.0f}×{pe[1]:.0f}×{pe[2]:.0f}mm",
                                    data=trimesh.exchange.stl.export_stl(pm_p),
                                    file_name=f"{stem_fw}_part{idx_p + 1}_{lbl_p}.stl", mime="model/stl",
                                    use_container_width=True, key=f"btn_dl_fw_part_{idx_p}_{lbl_p}")
                    except Exception as e:
                        st.error(f"거푸집 분할 실패: {e}")

        if fw_tr is not None or len(buf_fw.get("solid", {}).get("x", [])) > 0:
            fig_fw = build_formwork_preview_fig(
                buf_fw, fw_tr, opacity=float(st.session_state.formwork_opacity),
                show_model=bool(st.session_state.formwork_show_model), model_mesh=st.session_state.get("mesh"),
                split_parts=split_parts, explode_mm=float(st.session_state.fw_split_explode_mm) if split_parts else 0.0,
                cut_planes=cut_planes if cut_planes else None,
                show_offsets=bool(st.session_state.get("apply_offsets_flag", False)), height=740)
            st.plotly_chart(fig_fw, use_container_width=True, key="formwork_preview_chart", config={"displayModeBar": False})
        else:
            st.info("사이드바의 '거푸집 STL 자동생성 · 저장 · 불러오기'에서 거푸집을 생성하거나 STL을 업로드해 주세요.")
