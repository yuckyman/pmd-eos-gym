"""Herdr pane-graphics driver over the herdr socket API.

herdr (https://herdr.dev) is a terminal workspace manager that renders panes
with its own terminal emulator and repaints the composed surface in the host
terminal. Raw kitty-graphics escape sequences written by a pane's app are
processed by herdr's emulator and are only forwarded to the host terminal when
the attached *client* was started with `experimental.kitty_graphics = true`
(see src/client/mod.rs: `kitty_graphics_enabled` is fixed at attach time).

The supported, version-independent way to display images in a pane is herdr's
own socket API:

    pane.graphics.info   -> host cell pixel size (client must have graphics)
    pane.graphics.set    -> place one image (png | rgb | rgba, base64)
    pane.graphics.clear  -> remove the pane's image layer
    pane.graphics.stream -> dedicated socket for repeated frames:
                            ok ack, then per frame a JSON header line
                            followed by exactly data_length raw bytes.
                            One stream per pane; closing the socket clears
                            the layer (server logs outcome=stream_closed).

Wire format: newline-delimited JSON over a Unix domain socket. The 0.7.x
server accepts exactly one request per connection and closes it after the
response; the stream connection stays open until the client closes it.
No plugin or special identity is required -- any local socket client may call
pane.graphics.* (guarded only by experimental.kitty_graphics, server side).

Limits (0.7.5): pane.graphics.set data <= 512 KiB (base64); stream frames
<= 16 MiB. Formats: png, rgb, rgba (bgra only in >= 0.8.0).
"""

from __future__ import annotations

import base64
import json
import os
import socket
import time
from pathlib import Path


class HerdrError(RuntimeError):
    """Raised when herdr replies with an error response."""

    def __init__(self, code: str, message: str, raw: str = ""):
        super().__init__(f"herdr error {code}: {message}")
        self.code = code
        self.message = message
        self.raw = raw


class HerdrGraphics:
    """Thin newline-delimited-JSON client for herdr's Unix socket API."""

    def __init__(self, socket_path: str | None = None, timeout: float = 4.0):
        self.socket_path = socket_path or self._default_socket()
        self.timeout = timeout

    @staticmethod
    def _default_socket() -> str:
        env = os.environ.get("HERDR_SOCKET_PATH")
        if env:
            return env
        session = os.environ.get("HERDR_SESSION")
        if session:
            return str(Path.home() / ".config/herdr/sessions" / session / "herdr.sock")
        return str(Path.home() / ".config/herdr/herdr.sock")

    # -- low-level -----------------------------------------------------

    def _connect(self) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.socket_path)
        return s

    @staticmethod
    def _read_line(sock: socket.socket) -> str:
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
        return buf.decode("utf-8", "replace").strip()

    def rpc(self, method: str, params: dict, request_id: str | None = None) -> dict:
        """Send one request on a fresh connection and return the result dict.

        Raises HerdrError on an error response. A connection is used for a
        single request because 0.7.x closes the connection after responding.
        """
        rid = request_id or f"herdr-py:{method}"
        payload = json.dumps({"id": rid, "method": method, "params": params}) + "\n"
        sock = self._connect()
        try:
            sock.sendall(payload.encode())
            raw = self._read_line(sock)
        finally:
            sock.close()
        if not raw:
            raise HerdrError("no_response", "server closed without a response")
        resp = json.loads(raw)
        if "error" in resp:
            err = resp["error"]
            raise HerdrError(err.get("code", "unknown"), err.get("message", ""), raw)
        return resp.get("result") or {}

    def stream_open(self, pane_id: str, request_id: str = "herdr-py:stream") -> socket.socket:
        """Open a pane.graphics.stream socket. Caller owns the returned socket.

        The server replies with {"result":{"type":"ok"}} and keeps the
        connection open. Sending more than one stream for the same pane
        yields error code `stream_conflict`.
        """
        sock = self._connect()
        payload = json.dumps(
            {"id": request_id, "method": "pane.graphics.stream", "params": {"pane_id": pane_id}}
        ) + "\n"
        sock.sendall(payload.encode())
        raw = self._read_line(sock)
        resp = json.loads(raw)
        if "error" in resp:
            sock.close()
            err = resp["error"]
            raise HerdrError(err.get("code", "unknown"), err.get("message", ""), raw)
        return sock

    @staticmethod
    def stream_send_frame(
        sock: socket.socket,
        format_: str,
        image_width: int,
        image_height: int,
        data: bytes,
        placement: dict | None = None,
        sequence: int = 0,
        revision: int = 0,
        wait_ms: int = 10,
    ) -> str | None:
        """Write one frame to an open stream socket.

        herdr acks ok with silence -- it writes an error line only when the
        frame is rejected (then the stream closes). Returns None on silent
        accept, or the error text if the server pushed an error line.

        wait_ms: how long to poll for a rejection line. herdr never acks
        accepted frames, so this MUST stay small: the old 500/200ms defaults
        stalled every frame to ~2-5fps (measured 1.98fps @500ms, 73fps @10ms).
        """
        header = {
            "format": format_,
            "image_width": image_width,
            "image_height": image_height,
            "data_length": len(data),
            "placement": placement or {
                "viewport_col": 0,
                "viewport_row": 0,
                "grid_cols": 0,
                "grid_rows": 0,
            },
            "sequence": sequence,
            "revision": revision,
        }
        sock.sendall(json.dumps(header).encode() + b"\n" + data)
        sock.settimeout(wait_ms / 1000.0)
        try:
            line = HerdrGraphics._read_line(sock)
        except socket.timeout:
            return None
        finally:
            sock.settimeout(4.0)
        return line if line else None

    # -- graphics API --------------------------------------------------

    def info(self, pane_id: str) -> dict:
        return self.rpc("pane.graphics.info", {"pane_id": pane_id})

    def set_png(self, pane_id: str, png: bytes, width: int, height: int,
                placement: dict | None = None) -> dict:
        return self.set_image(pane_id, "png", png, width, height, placement)

    def set_rgba(self, pane_id: str, rgba: bytes, width: int, height: int,
                 placement: dict | None = None) -> dict:
        return self.set_image(pane_id, "rgba", rgba, width, height, placement)

    def set_image(self, pane_id: str, format_: str, data: bytes, width: int, height: int,
                  placement: dict | None = None) -> dict:
        if len(data) > 512 * 1024:
            raise HerdrError(
                "image_too_large",
                "pane.graphics.set accepts at most 512 KiB; use pane.graphics.stream for larger frames",
            )
        params = {
            "pane_id": pane_id,
            "format": format_,
            "image_width": width,
            "image_height": height,
            "data_base64": base64.b64encode(data).decode(),
            "placement": placement
            or {"viewport_col": 0, "viewport_row": 0, "grid_cols": 0, "grid_rows": 0},
        }
        return self.rpc("pane.graphics.set", params)

    def clear(self, pane_id: str) -> dict:
        return self.rpc("pane.graphics.clear", {"pane_id": pane_id})

    # -- session helpers -----------------------------------------------

    def focused_pane_id(self) -> str:
        snap = self.rpc("session.snapshot", {})
        return snap.get("snapshot", {}).get("focused_pane_id", "")

    def pane_rect(self, pane_id: str) -> dict | None:
        """Return the pane's outer cell rect from the session snapshot."""
        snap = self.rpc("session.snapshot", {})["snapshot"]
        for layout in snap.get("layouts", []):
            for pane in layout.get("panes", []):
                if pane.get("pane_id") == pane_id:
                    return pane.get("rect")
        return None


def fit_size(
    pane_rect: dict | None,
    cell_width_px: int,
    cell_height_px: int,
    image_w: int,
    image_h: int,
    margin_cols_left: int = 0,
    margin_cols_right: int = 0,
    max_scale: float = 4.0,
) -> tuple[int, int]:
    """Return the (w, h) pixel size a streamer should resize its frame to so
    that fit_placement can place it with NO clipping: the image fits inside
    (or exactly on) the placement grid it will compute.

    Must be used together with fit_placement using the same margins; sizing
    to the full pane and placing into a smaller (margin-reduced) box makes
    herdr clip the image (a zoomed crop).
    """
    if not pane_rect:
        return image_w, image_h
    cols = max(int(pane_rect.get("width", 0)) - margin_cols_left - margin_cols_right, 1)
    rows = max(int(pane_rect.get("height", 0)), 1)
    box_w, box_h = cols * cell_width_px, rows * cell_height_px
    ar = image_w / image_h
    box_ar = box_w / box_h
    if ar > box_ar:
        grid_cols = cols
        grid_rows = max(round(grid_cols * cell_width_px / (ar * cell_height_px)), 1)
    else:
        grid_rows = rows
        grid_cols = max(round(ar * grid_rows * cell_height_px / cell_width_px), 1)
    scale = min(grid_cols * cell_width_px / image_w, grid_rows * cell_height_px / image_h,
                max_scale)
    return max(int(image_w * scale), 1), max(int(image_h * scale), 1)


def fit_placement(
    pane_rect: dict | None,
    cell_width_px: int,
    cell_height_px: int,
    image_w: int,
    image_h: int,
    margin_rows_top: int = 0,
    margin_rows_bottom: int = 0,
    margin_cols_left: int = 0,
    margin_cols_right: int = 0,
    halign: str = "center",
) -> dict:
    """Compute a placement that displays image_w x image_h (px) inside the
    pane's cell rect with the aspect ratio preserved (letterboxed).

    margin_cols_left reserves that many columns (e.g. for a text-log panel) so
    the image is placed to the RIGHT of them and never overlaps the text.
    halign: "left" | "center" | "right" — horizontal alignment within the
    image region (right is nice for portrait screens with dead side space).

    Margins/halign are fully explicit here (no env defaults). Streamers that
    want the pmd_watch debug layout resolve env vars themselves and pass the
    values, so callers that explicitly want no margins (e.g. fullscreen) get
    them. Use with fit_size() — together they guarantee the frame fits the
    placement grid with no clipping.

    grid_cols == 0 makes herdr fill the pane's inner rect, so callers that
    pre-fit the image to the pane box may pass the zeros default instead.
    """
    if not pane_rect:
        return {"viewport_col": 0, "viewport_row": 0, "grid_cols": 0, "grid_rows": 0}
    cols = max(int(pane_rect.get("width", 0)) - margin_cols_left - margin_cols_right, 1)
    rows = max(int(pane_rect.get("height", 0)) - margin_rows_top - margin_rows_bottom, 1)
    box_w = cols * cell_width_px
    box_h = rows * cell_height_px
    ar = image_w / image_h
    box_ar = box_w / box_h
    if ar > box_ar:
        grid_cols = cols
        grid_rows = max(round(grid_cols * cell_width_px / (ar * cell_height_px)), 1)
    else:
        grid_rows = rows
        grid_cols = max(round(ar * grid_rows * cell_height_px / cell_width_px), 1)
    if halign == "right":
        viewport_col = margin_cols_left + max(cols - grid_cols, 0)
    elif halign == "left":
        viewport_col = margin_cols_left
    else:
        viewport_col = margin_cols_left + max((cols - grid_cols) // 2, 0)
    viewport_row = margin_rows_top + max((rows - grid_rows) // 2, 0)
    return {
        "viewport_col": viewport_col,
        "viewport_row": viewport_row,
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
    }


def png_bytes_rgb(rgb: bytes, width: int, height: int, compress_level: int = 1) -> bytes:
    """Encode raw RGB bytes to PNG (PIL) so frames are small and globally
    different between changes (safe against herdr's content fingerprinting)."""
    import io

    from PIL import Image
    import numpy as np

    arr = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()
