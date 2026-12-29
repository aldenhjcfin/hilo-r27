from __future__ import annotations

import base64
from collections import deque
import heapq
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image


TARGET_WIDTH = 1100
BASE_DIR = Path(__file__).resolve().parent

# Si queda algún borde rojizo u oscuro muy fino, sube ERASE_RADIUS a 4.
# Si la piel cercana al borde negro se corta de más, baja SKIN_THRESH a 12.0.
ERASE_RADIUS = 3
SKIN_THRESH = 16.0


def find_source_image(folder: Path) -> Path:
    for name in (
        "hilo.jpeg", "hilo.jpg", "hilo.png", "hilo.webp",
        "hilo.jpeg.jpeg", "hilo.jpg.jpg", "hilo.png.png",
    ):
        p = folder / name
        if p.is_file():
            return p
    candidates = []
    for ext in ("*.jpeg", "*.jpg", "*.png", "*.webp"):
        for p in folder.glob(ext):
            if p.stem in ("mano_izq", "mano_der", "hilo_rojo"):
                continue
            try:
                with Image.open(p) as im:
                    w, h = im.size
                if w > h * 1.8:
                    candidates.append((p.stat().st_mtime, p))
            except OSError:
                continue
    if not candidates:
        raise FileNotFoundError(
            "No encontré la foto horizontal de las manos en esta carpeta. "
            "Guárdala aquí como 'hilo.jpeg' y vuelve a correr el script."
        )
    candidates.sort(reverse=True)
    return candidates[0][1]


def crop_side_borders(arr: np.ndarray) -> np.ndarray:
    h, w, _ = arr.shape
    top_band = arr[: max(4, int(h * 0.08)), :, :].mean(axis=(0, 2))
    bot_band = arr[min(h - 4, int(h * 0.92)) :, :, :].mean(axis=(0, 2))
    border_col = (top_band > 14.0) & (bot_band > 14.0)

    limit_l = int(w * 0.08)
    limit_r = int(w * 0.92)
    left_hits = np.nonzero(border_col[:limit_l])[0]
    right_hits = np.nonzero(border_col[limit_r:])[0]

    x0 = int(left_hits[-1]) + 2 if len(left_hits) else 0
    x1 = limit_r + int(right_hits[0]) - 2 if len(right_hits) else w
    if x1 - x0 < int(w * 0.72):
        return arr
    return arr[:, x0:x1, :]


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def remove_small_components(mask: np.ndarray, min_size: int = 15) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    clean = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        comp = []
        q = deque([(sx, sy)])
        seen[sy, sx] = True
        while q:
            x, y = q.popleft()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((nx, ny))
        if len(comp) >= min_size:
            for x, y in comp:
                clean[y, x] = True
    return clean


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    comps: list[np.ndarray] = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        comp = np.zeros((h, w), dtype=bool)
        q = deque([(sx, sy)])
        seen[sy, sx] = True
        while q:
            x, y = q.popleft()
            comp[y, x] = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((nx, ny))
        comps.append(comp)
    return comps


def inpaint_hands(rgb: np.ndarray, hole: np.ndarray, skin_thresh: float = 16.0) -> tuple[np.ndarray, int]:
    """Limpia el hilo sin sangrar el fondo negro dentro del dedo ni sacar manchas grises afuera."""
    h, w, _ = rgb.shape
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    out = gray.copy()

    # Todo píxel del hilo arranca en negro puro (elimina de raíz las nubes grises en el cielo negro)
    out[hole] = 0.0

    clean_skin = (~hole) & (gray > skin_thresh)
    # Solo separa los pedazos del hilo que cruzan o rozan la piel (el corazón en el centro queda en 0)
    hole_on_skin = hole & dilate(clean_skin, radius=12)
    comps = connected_components(hole_on_skin)
    rng = np.random.default_rng(42)
    reconstructed = 0

    def find_band(cx: int, y_hint: float) -> tuple[float, float] | None:
        if cx < 0 or cx >= w:
            return None
        lo = max(0, int(round(y_hint)) - 26)
        hi = min(h, int(round(y_hint)) + 27)
        valid_ys = [y for y in range(lo, hi) if (not hole[y, cx]) and gray[y, cx] > skin_thresh]
        if not valid_ys:
            return None
        yc = min(valid_ys, key=lambda y: abs(y - y_hint))

        yt = yc
        while yt > 0 and (not hole[yt - 1, cx]) and gray[yt - 1, cx] > skin_thresh:
            yt -= 1
        yb = yc
        while yb < h - 1 and (not hole[yb + 1, cx]) and gray[yb + 1, cx] > skin_thresh:
            yb += 1

        # Si el hueco aún toca el borde superior o inferior en esta columna, sigue siendo zona del lazo
        if (yt > 0 and hole[yt - 1, cx]) or (yb < h - 1 and hole[yb + 1, cx]):
            return None

        yt_f = float(yt) - float(np.clip((gray[yt, cx] - skin_thresh) / 30.0, 0.0, 0.8))
        yb_f = float(yb) + float(np.clip((gray[yb, cx] - skin_thresh) / 30.0, 0.0, 0.8))
        return yt_f, yb_f

    def sample_profile(cols_list: list[tuple[int, float, float]], v: float) -> float:
        vals = []
        for cx, yt, yb in cols_list:
            yf = yt + v * (yb - yt)
            y0 = max(0, min(h - 1, int(math.floor(yf))))
            y1 = min(h - 1, y0 + 1)
            frac = yf - math.floor(yf)
            vals.append(float(gray[y0, cx]) * (1.0 - frac) + float(gray[y1, cx]) * frac)
        return float(np.median(vals))

    vs = np.linspace(0.0, 1.0, 101)

    for comp in comps:
        skin_touch = dilate(comp, radius=2) & clean_skin
        tys, txs = np.nonzero(skin_touch)
        if len(txs) == 0:
            continue

        y_seed = float(np.median(tys))
        x_min_s = int(txs.min())
        x_max_s = int(txs.max())

        left_cols: list[tuple[int, float, float]] = []
        y_curr = y_seed
        for cx in range(x_min_s - 1, max(-1, x_min_s - 42), -1):
            b = find_band(cx, y_curr)
            if b is not None:
                left_cols.append((cx, b[0], b[1]))
                y_curr = 0.5 * (b[0] + b[1])
                if len(left_cols) >= 5:
                    break

        right_cols: list[tuple[int, float, float]] = []
        y_curr = y_seed
        for cx in range(x_max_s + 1, min(w, x_max_s + 42)):
            b = find_band(cx, y_curr)
            if b is not None:
                right_cols.append((cx, b[0], b[1]))
                y_curr = 0.5 * (b[0] + b[1])
                if len(right_cols) >= 5:
                    break

        if left_cols and right_cols:
            med_h_l = float(np.median([b[2] - b[1] for b in left_cols]))
            med_h_r = float(np.median([b[2] - b[1] for b in right_cols]))
            if med_h_r > med_h_l * 1.8:
                right_cols = [(cx, yt, yt + med_h_l * 1.12) for cx, yt, _ in right_cols]
            elif med_h_l > med_h_r * 1.8:
                left_cols = [(cx, yt, yt + med_h_r * 1.12) for cx, yt, _ in left_cols]

            xL = float(np.mean([c[0] for c in left_cols]))
            ytL = float(np.median([c[1] for c in left_cols]))
            ybL = float(np.median([c[2] for c in left_cols]))

            xR = float(np.mean([c[0] for c in right_cols]))
            ytR = float(np.median([c[1] for c in right_cols]))
            ybR = float(np.median([c[2] for c in right_cols]))

            prof_l = np.array([sample_profile(left_cols, float(v)) for v in vs], dtype=np.float32)
            prof_r = np.array([sample_profile(right_cols, float(v)) for v in vs], dtype=np.float32)

            diffs = [
                abs(float(gray[y, cx]) - float(gray[y - 1, cx]))
                for cx, yt, yb in (left_cols + right_cols)
                for y in range(max(1, int(yt) + 3), min(h - 1, int(yb) - 3))
            ]
            grain_std = float(np.clip(float(np.median(diffs)) * 0.45, 0.0, 2.2)) if diffs else 0.8

            cys, cxs = np.nonzero(comp)
            for y, x in zip(cys.tolist(), cxs.tolist()):
                t = (x - xL) / max(xR - xL, 1.0)
                t_env = float(np.clip(t, -0.35, 1.35))
                t_mix = float(np.clip(t, 0.0, 1.0))
                yt_x = ytL + t_env * (ytR - ytL)
                yb_x = ybL + t_env * (ybR - ybL)

                # Todo lo que sobresale del borde del dedo queda en negro puro
                if y < yt_x or y > yb_x:
                    out[y, x] = 0.0
                    continue

                v = float(np.clip((y - yt_x) / max(yb_x - yt_x, 1.0), 0.0, 1.0))
                vl = float(np.interp(v, vs, prof_l))
                vr = float(np.interp(v, vs, prof_r))
                val = vl * (1.0 - t_mix) + vr * t_mix

                d_edge = min(y - yt_x, yb_x - y)
                edge_soft = float(np.clip(d_edge / 1.25, 0.0, 1.0))
                val *= edge_soft

                if 0.08 < v < 0.92 and edge_soft >= 1.0 and grain_std > 0.1:
                    val += float(rng.normal(0.0, grain_std))

                out[y, x] = float(np.clip(val, 0.0, 255.0))
            reconstructed += 1
        else:
            # Respaldo solo-piel si alguna marca tocó un único lado
            fill_val = np.where(clean_skin, gray, 0.0).astype(np.float32)
            fill_w = clean_skin.astype(np.float32)
            for _ in range(18):
                vp = np.pad(fill_val, 1, mode="edge")
                wp = np.pad(fill_w, 1, mode="edge")
                sv = vp[:-2, 1:-1] + vp[2:, 1:-1] + vp[1:-1, :-2] + vp[1:-1, 2:]
                sw = wp[:-2, 1:-1] + wp[2:, 1:-1] + wp[1:-1, :-2] + wp[1:-1, 2:]
                upd = comp & (sw >= 2.0) & (fill_w == 0.0)
                fill_val[upd] = sv[upd] / sw[upd]
                fill_w[upd] = 1.0
            cys, cxs = np.nonzero(comp & (fill_w > 0.0))
            for y, x in zip(cys.tolist(), cxs.tolist()):
                out[y, x] = fill_val[y, x]

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out_u8[out_u8 < 10] = 0
    return out_u8, reconstructed


def compute_thread_order(core_mask: np.ndarray, zone_mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    h, w = core_mask.shape
    mid_x = w // 2

    left_limit = max(1, int(w * 0.36))
    ly_c, lx_c = np.nonzero(core_mask[:, :left_limit])
    if len(lx_c) == 0:
        ly_c, lx_c = np.nonzero(core_mask[:, :mid_x])
    li = int(np.argmin(lx_c + 0.15 * ly_c))
    left_seed = (int(lx_c[li]), int(ly_c[li]))

    right_start = min(w - 1, int(w * 0.64))
    ry_c, rx_c = np.nonzero(core_mask[:, right_start:])
    if len(rx_c) == 0:
        right_start = mid_x
        ry_c, rx_c = np.nonzero(core_mask[:, right_start:])
    ri = int(np.argmin(ry_c))
    right_seed = (right_start + int(rx_c[ri]), int(ry_c[ri]))

    visited = np.zeros((h, w), dtype=bool)
    dist = np.full((h, w), float("inf"), dtype=np.float32)
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (1, 1, 1.4142),
    )

    pq: list[tuple[float, int, int]] = []
    for sx, sy in (left_seed, right_seed):
        dist[sy, sx] = 0.0
        heapq.heappush(pq, (0.0, sx, sy))

    while True:
        while pq:
            d0, x, y = heapq.heappop(pq)
            if visited[y, x]:
                continue
            visited[y, x] = True
            for dx, dy, cost in neighbors:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and core_mask[ny, nx] and not visited[ny, nx]:
                    nd = d0 + cost
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        heapq.heappush(pq, (nd, nx, ny))

        rem_y, rem_x = np.nonzero(core_mask & (~visited))
        if len(rem_y) == 0:
            break
        vis_y, vis_x = np.nonzero(visited)
        step_v = max(1, len(vis_x) // 800)
        step_r = max(1, len(rem_x) // 1200)
        vx, vy = vis_x[::step_v].astype(np.float32), vis_y[::step_v].astype(np.float32)
        rx, ry = rem_x[::step_r].astype(np.float32), rem_y[::step_r].astype(np.float32)

        best_d2 = float("inf")
        best_v = 0
        best_r = 0
        for start in range(0, len(rx), 256):
            cx = rx[start : start + 256, None]
            cy = ry[start : start + 256, None]
            d2 = (cx - vx[None, :]) ** 2 + (cy - vy[None, :]) ** 2
            flat_idx = int(np.argmin(d2))
            val = float(d2.ravel()[flat_idx])
            if val < best_d2:
                best_d2 = val
                r_i, v_i = divmod(flat_idx, len(vx))
                best_r = start + r_i
                best_v = v_i

        jx, jy = int(rx[best_r]), int(ry[best_r])
        fx, fy = int(vx[best_v]), int(vy[best_v])
        nd = float(dist[fy, fx]) + min(math.sqrt(best_d2), 42.0)
        if nd < dist[jy, jx]:
            dist[jy, jx] = nd
        heapq.heappush(pq, (dist[jy, jx], jx, jy))

    known = core_mask.copy()
    for _ in range(5):
        pending = zone_mask & (~known)
        if not np.any(pending):
            break
        dp = np.pad(np.where(known, dist, 0.0), 1, constant_values=0.0)
        kp = np.pad(known.astype(np.float32), 1, constant_values=0.0)
        sd = dp[:-2, 1:-1] + dp[2:, 1:-1] + dp[1:-1, :-2] + dp[1:-1, 2:]
        sk = kp[:-2, 1:-1] + kp[2:, 1:-1] + kp[1:-1, :-2] + kp[1:-1, 2:]
        upd = pending & (sk > 0)
        dist[upd] = sd[upd] / sk[upd]
        known[upd] = True

    return dist, left_seed, right_seed


def crop_hand(gray: np.ndarray, x_start: int, x_end: int) -> tuple[Image.Image, dict]:
    sub = gray[:, x_start:x_end]
    ys, xs = np.nonzero(sub > 14)
    if len(xs) == 0:
        return Image.fromarray(np.zeros((2, 2), dtype=np.uint8)), {"x": x_start, "y": 0, "w": 2, "h": 2}
    y0 = max(0, int(ys.min()) - 4)
    y1 = min(sub.shape[0], int(ys.max()) + 5)
    x0 = max(0, int(xs.min()) - 4)
    x1 = min(sub.shape[1], int(xs.max()) + 5)
    patch = sub[y0:y1, x0:x1]
    rgb = np.stack([patch, patch, patch], axis=-1)
    return Image.fromarray(rgb, mode="RGB"), {
        "x": x_start + x0,
        "y": y0,
        "w": x1 - x0,
        "h": y1 - y0,
    }


def main() -> None:
    src_path = find_source_image(BASE_DIR)
    print(f"Usando imagen: {src_path.name}")

    im = Image.open(src_path).convert("RGB")
    arr = crop_side_borders(np.asarray(im, dtype=np.uint8))

    if arr.shape[1] > TARGET_WIDTH:
        new_h = round(arr.shape[0] * TARGET_WIDTH / arr.shape[1])
        arr = np.asarray(Image.fromarray(arr).resize((TARGET_WIDTH, new_h), Image.Resampling.LANCZOS), dtype=np.uint8)

    rgb = arr.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    redness = r - np.maximum(g, b)
    ratio = redness / (r + 1.0)

    print("Separando el hilo rojo de las manos...")
    core_raw = (redness > 26.0) & (r > 42.0) & (ratio > 0.28)
    core_mask = remove_small_components(core_raw, min_size=15)
    if not np.any(core_mask):
        raise RuntimeError("No se detectaron píxeles rojos del hilo en la imagen.")

    zone_mask = dilate(core_mask, radius=2)
    soft_alpha = np.clip((redness - 10.0) / 34.0, 0.0, 1.0)
    string_alpha = np.where(core_mask, np.maximum(soft_alpha, 0.80), np.where(zone_mask, soft_alpha, 0.0))

    # Borra el hilo y reconstruye cada dedo siguiendo su contorno limpio
    hole = dilate(core_mask, radius=ERASE_RADIUS) | (dilate(core_mask, radius=ERASE_RADIUS + 1) & (redness > 8.0))
    clean_gray, fixed_zones = inpaint_hands(rgb, hole, skin_thresh=SKIN_THRESH)
    print(f"Manos limpiadas: {fixed_zones} zonas reconstruidas sin blur.")

    active_y = np.nonzero((clean_gray > 14).any(axis=1) | (string_alpha > 0.1).any(axis=1))[0]
    y_top = max(0, int(active_y[0]) - 22)
    y_bot = min(arr.shape[0], int(active_y[-1]) + 23)

    arr = arr[y_top:y_bot]
    clean_gray = clean_gray[y_top:y_bot]
    core_mask = core_mask[y_top:y_bot]
    zone_mask = zone_mask[y_top:y_bot]
    string_alpha = string_alpha[y_top:y_bot]
    h, w = clean_gray.shape
    mid_x = w // 2

    print("Calculando el recorrido exacto del hilo...")
    dist, left_seed, right_seed = compute_thread_order(core_mask, zone_mask)

    draw_mask = (string_alpha > 0.08) & np.isfinite(dist)
    ys, xs = np.nonzero(draw_mask)
    d_vals = dist[ys, xs]
    d_max = float(np.max(d_vals)) if len(d_vals) else 1.0
    t_bytes = np.clip(np.round((d_vals / max(d_max, 1.0)) * 255.0), 0, 255).astype(np.uint8)
    a_bytes = np.clip(np.round(string_alpha[ys, xs] * 255.0), 0, 255).astype(np.uint8)

    order = np.argsort(t_bytes, kind="stable")
    buf = bytearray()
    for idx in order:
        px = int(xs[idx])
        py = int(ys[idx])
        pr, pg, pb = (int(arr[py, px, c]) for c in range(3))
        buf.extend(struct.pack("<HHBBBBB", px, py, int(t_bytes[idx]), pr, pg, pb, int(a_bytes[idx])))

    c_start, c_end = int(w * 0.37), int(w * 0.64)
    cy_c, cx_c = np.nonzero(core_mask[:, c_start:c_end])
    if len(cx_c):
        heart_x = float(c_start + np.median(cx_c))
        heart_y = float(np.percentile(cy_c, 42))
    else:
        heart_x, heart_y = w * 0.5, h * 0.45

    left_img, left_meta = crop_hand(clean_gray, 0, mid_x)
    right_img, right_meta = crop_hand(clean_gray, mid_x, w)
    left_img.save(BASE_DIR / "mano_izq.png")
    right_img.save(BASE_DIR / "mano_der.png")

    payload = {
        "w": w,
        "h": h,
        "left": left_meta,
        "right": right_meta,
        "leftSeed": {"x": left_seed[0], "y": left_seed[1]},
        "rightSeed": {"x": right_seed[0], "y": right_seed[1]},
        "heart": {"x": round(heart_x, 1), "y": round(heart_y, 1)},
        "count": len(order),
        "pixelsB64": base64.b64encode(bytes(buf)).decode("ascii"),
    }
    js_path = BASE_DIR / "hilo_data.js"
    js_path.write_text("window.HILO_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")

    print(f"Listo: mano_izq.png, mano_der.png y hilo_data.js ({len(order):,} píxeles del hilo).")
    print("Ahora recarga index.html en tu navegador con Ctrl + F5.")


if __name__ == "__main__":
    main()