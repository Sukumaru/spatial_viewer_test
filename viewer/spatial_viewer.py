#!/usr/bin/env python3
"""
Spatial Omics Viewer — Interactive viewer for Visium and MERFISH data.
Uses OpenGL (via D3D12 on WSL2) for all rendering.
"""

import sys
import json
import struct
import ctypes
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QComboBox, QLabel, QPushButton, QFileDialog, QSlider, QCheckBox,
    QGroupBox, QSplitter, QStatusBar,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QSurfaceFormat, QWheelEvent
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from OpenGL.GL import *
from OpenGL.GL import shaders

# ---------------------------------------------------------------------------
# Shader sources
# ---------------------------------------------------------------------------

TEXTURE_VERT = """
#version 130
in vec2 aPos;
in vec2 aUV;
out vec2 vUV;
uniform mat4 uMVP;
void main() {
    vUV = aUV;
    gl_Position = uMVP * vec4(aPos, 0.0, 1.0);
}
"""

TEXTURE_FRAG = """
#version 130
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTexture;
void main() {
    fragColor = texture(uTexture, vUV);
}
"""

SPOT_VERT = """
#version 130
in vec2 aPos;
in vec4 aColor;
out vec4 vColor;
uniform mat4 uMVP;
uniform float uPointSize;
void main() {
    vColor = aColor;
    gl_PointSize = uPointSize;
    gl_Position = uMVP * vec4(aPos, 0.0, 1.0);
}
"""

SPOT_FRAG = """
#version 130
in vec4 vColor;
out vec4 fragColor;
void main() {
    // Circular point via distance from center
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
    fragColor = vColor;
}
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CATEGORICAL_PALETTE = [
    (228, 26, 28), (55, 126, 184), (77, 175, 74),
    (152, 78, 163), (255, 127, 0), (255, 255, 51),
    (166, 86, 40), (247, 129, 191), (153, 153, 153),
]


def make_ortho(left, right, bottom, top, near=-1.0, far=1.0):
    """Build a column-major orthographic projection matrix (4×4 float32)."""
    dx = right - left
    dy = top - bottom
    dz = far - near
    return np.array([
        2 / dx, 0, 0, 0,
        0, 2 / dy, 0, 0,
        0, 0, -2 / dz, 0,
        -(right + left) / dx, -(top + bottom) / dy, -(far + near) / dz, 1,
    ], dtype=np.float32)


def viridis_approx(t: np.ndarray) -> np.ndarray:
    """Attempt a rough viridis map: t ∈ [0,1] → (N,3) uint8."""
    r = (68 + t * (253 - 68)).astype(np.uint8)
    g = (1 + t * (231 - 1)).astype(np.uint8)
    b = (84 + t * (37 - 84)).astype(np.uint8)
    return np.column_stack([r, g, b])


# ---------------------------------------------------------------------------
# OpenGL canvas
# ---------------------------------------------------------------------------

class SpatialCanvas(QOpenGLWidget):
    """OpenGL-accelerated canvas for spatial omics data."""

    def __init__(self, main_window: "SpatialViewer"):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 0)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self.main = main_window
        self.setMinimumSize(600, 600)
        self.setMouseTracking(True)

        # View state
        self.scale = 1.0
        self.offset = np.array([0.0, 0.0])
        self._dragging = False
        self._last_pos = None

        # Data state
        self.spots_df: pd.DataFrame | None = None
        self._spot_positions: np.ndarray | None = None  # (N,2) float32
        self._spot_colors: np.ndarray | None = None     # (N,4) float32
        self._data_extent = (1.0, 1.0)  # (w, h) of data

        # Display options
        self.show_tissue = True
        self.show_spots = True
        self.spot_size = 5.0
        self.spot_alpha = 0.7

        # GL resources (created in initializeGL)
        self._tex_program = None
        self._spot_program = None
        self._tissue_tex = 0
        self._tissue_size = (0, 0)
        self._quad_vao = 0
        self._quad_vbo = 0
        self._spot_vao = 0
        self._spot_pos_vbo = 0
        self._spot_col_vbo = 0
        self._gl_ready = False

    # ------------------------------------------------------------------
    # GL lifecycle
    # ------------------------------------------------------------------

    def initializeGL(self):
        glClearColor(0.12, 0.12, 0.12, 1.0)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_PROGRAM_POINT_SIZE)

        # Compile shaders
        self._tex_program = shaders.compileProgram(
            shaders.compileShader(TEXTURE_VERT, GL_VERTEX_SHADER),
            shaders.compileShader(TEXTURE_FRAG, GL_FRAGMENT_SHADER),
        )
        self._spot_program = shaders.compileProgram(
            shaders.compileShader(SPOT_VERT, GL_VERTEX_SHADER),
            shaders.compileShader(SPOT_FRAG, GL_FRAGMENT_SHADER),
        )

        # Fullscreen-ish quad (positions + UVs filled when texture is loaded)
        self._quad_vao = glGenVertexArrays(1)
        self._quad_vbo = glGenBuffers(1)

        # Spot buffers
        self._spot_vao = glGenVertexArrays(1)
        self._spot_pos_vbo = glGenBuffers(1)
        self._spot_col_vbo = glGenBuffers(1)

        self._gl_ready = True

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT)
        mvp = self._build_mvp()

        if self.show_tissue and self._tissue_tex:
            self._draw_tissue(mvp)

        if self.show_spots and self._spot_positions is not None:
            self._draw_spots(mvp)

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _build_mvp(self) -> np.ndarray:
        w, h = self.width(), self.height()
        # Viewport in data-space
        left = -self.offset[0] / self.scale
        top = -self.offset[1] / self.scale
        right = left + w / self.scale
        bottom = top + h / self.scale
        return make_ortho(left, right, bottom, top)

    def _draw_tissue(self, mvp: np.ndarray):
        tw, th = self._tissue_size
        if tw == 0:
            return

        # Quad: two triangles covering (0,0)→(tw,th), UVs 0→1
        verts = np.array([
            0, 0, 0, 0,
            tw, 0, 1, 0,
            tw, th, 1, 1,
            0, 0, 0, 0,
            tw, th, 1, 1,
            0, th, 0, 1,
        ], dtype=np.float32)

        glUseProgram(self._tex_program)
        glUniformMatrix4fv(
            glGetUniformLocation(self._tex_program, "uMVP"), 1, GL_FALSE, mvp
        )
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._tissue_tex)
        glUniform1i(glGetUniformLocation(self._tex_program, "uTexture"), 0)

        glBindVertexArray(self._quad_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._quad_vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_DYNAMIC_DRAW)

        loc_pos = glGetAttribLocation(self._tex_program, "aPos")
        loc_uv = glGetAttribLocation(self._tex_program, "aUV")
        stride = 4 * 4  # 4 floats × 4 bytes
        glEnableVertexAttribArray(loc_pos)
        glVertexAttribPointer(loc_pos, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(loc_uv)
        glVertexAttribPointer(loc_uv, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(8))

        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)

    def _draw_spots(self, mvp: np.ndarray):
        n = len(self._spot_positions)
        if n == 0:
            return

        glUseProgram(self._spot_program)
        glUniformMatrix4fv(
            glGetUniformLocation(self._spot_program, "uMVP"), 1, GL_FALSE, mvp
        )
        glUniform1f(
            glGetUniformLocation(self._spot_program, "uPointSize"),
            self.spot_size * self.scale,
        )

        glBindVertexArray(self._spot_vao)

        # Positions
        glBindBuffer(GL_ARRAY_BUFFER, self._spot_pos_vbo)
        loc_pos = glGetAttribLocation(self._spot_program, "aPos")
        glEnableVertexAttribArray(loc_pos)
        glVertexAttribPointer(loc_pos, 2, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))

        # Colors
        glBindBuffer(GL_ARRAY_BUFFER, self._spot_col_vbo)
        loc_col = glGetAttribLocation(self._spot_program, "aColor")
        glEnableVertexAttribArray(loc_col)
        glVertexAttribPointer(loc_col, 4, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))

        glDrawArrays(GL_POINTS, 0, n)
        glBindVertexArray(0)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def set_tissue_image(self, path: str):
        """Upload a tissue image as an OpenGL texture."""
        img = Image.open(path).convert("RGBA")
        pixels = np.array(img)
        h, w = pixels.shape[:2]
        self._tissue_size = (w, h)

        self.makeCurrent()
        if self._tissue_tex:
            glDeleteTextures([self._tissue_tex])
        self._tissue_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self._tissue_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, pixels,
        )
        self.doneCurrent()
        self._update_extent()
        self.update()

    def set_spots(self, df: pd.DataFrame, x_col: str = "x", y_col: str = "y"):
        """Upload spot positions and default gray colours to the GPU."""
        self.spots_df = df.copy()
        self.spots_df["_x"] = df[x_col].astype(np.float32)
        self.spots_df["_y"] = df[y_col].astype(np.float32)

        self._spot_positions = np.column_stack([
            self.spots_df["_x"].values,
            self.spots_df["_y"].values,
        ]).astype(np.float32)

        n = len(df)
        gray = np.full((n, 4), [0.4, 0.4, 0.4, self.spot_alpha], dtype=np.float32)
        self._spot_colors = gray

        self._upload_spot_buffers()
        self._update_extent()
        self.update()

    def color_by_column(self, column: str):
        """Re-colour spots by a data column (categorical or numeric)."""
        if self.spots_df is None:
            return

        values = self.spots_df[column]
        n = len(values)

        if values.dtype == object:
            categories = values.unique()
            cat_map = {
                cat: CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)]
                for i, cat in enumerate(categories)
            }
            rgb = np.array([cat_map[v] for v in values], dtype=np.float32) / 255.0
        else:
            vmin, vmax = values.min(), values.max()
            rng = vmax - vmin if vmax != vmin else 1.0
            t = ((values.values - vmin) / rng).astype(np.float32)
            rgb = viridis_approx(t).astype(np.float32) / 255.0

        alpha = np.full((n, 1), self.spot_alpha, dtype=np.float32)
        self._spot_colors = np.hstack([rgb, alpha]).astype(np.float32)
        self._upload_spot_buffers(colors_only=True)
        self.update()

    def reset_spot_colors(self):
        if self._spot_positions is None:
            return
        n = len(self._spot_positions)
        self._spot_colors = np.full((n, 4), [0.4, 0.4, 0.4, self.spot_alpha], dtype=np.float32)
        self._upload_spot_buffers(colors_only=True)
        self.update()

    def _upload_spot_buffers(self, colors_only: bool = False):
        self.makeCurrent()
        if not colors_only:
            glBindBuffer(GL_ARRAY_BUFFER, self._spot_pos_vbo)
            glBufferData(
                GL_ARRAY_BUFFER, self._spot_positions.nbytes,
                self._spot_positions, GL_STATIC_DRAW,
            )
        glBindBuffer(GL_ARRAY_BUFFER, self._spot_col_vbo)
        glBufferData(
            GL_ARRAY_BUFFER, self._spot_colors.nbytes,
            self._spot_colors, GL_DYNAMIC_DRAW,
        )
        self.doneCurrent()

    def _update_extent(self):
        w = max(self._tissue_size[0], 1)
        h = max(self._tissue_size[1], 1)
        if self._spot_positions is not None:
            w = max(w, self._spot_positions[:, 0].max())
            h = max(h, self._spot_positions[:, 1].max())
        self._data_extent = (float(w), float(h))

    # ------------------------------------------------------------------
    # View manipulation
    # ------------------------------------------------------------------

    def fit_to_view(self):
        dw, dh = self._data_extent
        sx = (self.width() - 40) / dw
        sy = (self.height() - 40) / dh
        self.scale = min(sx, sy)
        self.offset = np.array([20.0, 20.0])
        self.update()

    def screen_to_data(self, sx: float, sy: float):
        return (
            (sx - self.offset[0]) / self.scale,
            (sy - self.offset[1]) / self.scale,
        )

    # ------------------------------------------------------------------
    # Input events
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent):
        mx, my = event.position().x(), event.position().y()
        old = self.screen_to_data(mx, my)

        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale = max(0.01, min(100, self.scale * factor))

        new = self.screen_to_data(mx, my)
        self.offset[0] += (new[0] - old[0]) * self.scale
        self.offset[1] += (new[1] - old[1]) * self.scale
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.pos()

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def mouseMoveEvent(self, event):
        if self._dragging and self._last_pos:
            delta = event.pos() - self._last_pos
            self.offset[0] += delta.x()
            self.offset[1] += delta.y()
            self._last_pos = event.pos()
            self.update()

        pos = event.position()
        dx, dy = self.screen_to_data(pos.x(), pos.y())
        self.main.update_status(f"Position: ({dx:.1f}, {dy:.1f})  Zoom: {self.scale:.2f}×")


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class SpatialViewer(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spatial Omics Viewer (OpenGL)")
        self.setGeometry(100, 100, 1200, 800)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # --- Controls panel ---
        controls = QWidget()
        controls.setMaximumWidth(300)
        cl = QVBoxLayout(controls)

        # Load section
        grp_load = QGroupBox("Load Data")
        ll = QVBoxLayout(grp_load)
        btn_visium = QPushButton("Load Visium")
        btn_visium.clicked.connect(self._load_visium)
        ll.addWidget(btn_visium)
        btn_merfish = QPushButton("Load MERFISH")
        btn_merfish.clicked.connect(self._load_merfish)
        ll.addWidget(btn_merfish)
        cl.addWidget(grp_load)

        # Display section
        grp_display = QGroupBox("Display")
        dl = QVBoxLayout(grp_display)

        self.cb_tissue = QCheckBox("Show Tissue Image")
        self.cb_tissue.setChecked(True)
        self.cb_tissue.stateChanged.connect(self._toggle_tissue)
        dl.addWidget(self.cb_tissue)

        self.cb_spots = QCheckBox("Show Spots / Cells")
        self.cb_spots.setChecked(True)
        self.cb_spots.stateChanged.connect(self._toggle_spots)
        dl.addWidget(self.cb_spots)

        dl.addWidget(QLabel("Spot Size:"))
        self.sl_size = QSlider(Qt.Orientation.Horizontal)
        self.sl_size.setRange(1, 30)
        self.sl_size.setValue(5)
        self.sl_size.valueChanged.connect(self._set_spot_size)
        dl.addWidget(self.sl_size)

        dl.addWidget(QLabel("Opacity:"))
        self.sl_alpha = QSlider(Qt.Orientation.Horizontal)
        self.sl_alpha.setRange(5, 100)
        self.sl_alpha.setValue(70)
        self.sl_alpha.valueChanged.connect(self._set_alpha)
        dl.addWidget(self.sl_alpha)

        cl.addWidget(grp_display)

        # Color-by section
        grp_color = QGroupBox("Color By")
        col_l = QVBoxLayout(grp_color)
        self.combo_color = QComboBox()
        self.combo_color.currentTextChanged.connect(self._color_changed)
        col_l.addWidget(self.combo_color)
        cl.addWidget(grp_color)

        # View section
        grp_view = QGroupBox("View")
        vl = QVBoxLayout(grp_view)
        btn_fit = QPushButton("Fit to View")
        btn_fit.clicked.connect(lambda: self.canvas.fit_to_view())
        vl.addWidget(btn_fit)
        cl.addWidget(grp_view)

        cl.addStretch()

        # --- Canvas ---
        self.canvas = SpatialCanvas(self)

        # --- Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(controls)
        splitter.addWidget(self.canvas)
        splitter.setSizes([250, 950])
        root.addWidget(splitter)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage("Ready — Load Visium or MERFISH data to begin")

    def update_status(self, msg: str):
        self._status.showMessage(msg)

    # ------------------------------------------------------------------
    # Control callbacks
    # ------------------------------------------------------------------

    def _toggle_tissue(self, state):
        self.canvas.show_tissue = state == Qt.CheckState.Checked.value
        self.canvas.update()

    def _toggle_spots(self, state):
        self.canvas.show_spots = state == Qt.CheckState.Checked.value
        self.canvas.update()

    def _set_spot_size(self, value):
        self.canvas.spot_size = float(value)
        self.canvas.update()

    def _set_alpha(self, value):
        self.canvas.spot_alpha = value / 100.0
        col = self.combo_color.currentText()
        if col and col != "(none)":
            self.canvas.color_by_column(col)
        else:
            self.canvas.reset_spot_colors()

    def _color_changed(self, column: str):
        if column and column != "(none)" and self.canvas.spots_df is not None:
            self.canvas.color_by_column(column)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_visium(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Visium spatial folder")
        if not folder:
            return

        folder = Path(folder)
        spatial = folder / "spatial" if (folder / "spatial").exists() else folder

        # Tissue image
        for name in ("tissue_hires_image.png", "tissue_lowres_image.png"):
            img = spatial / name
            if img.exists():
                self.canvas.set_tissue_image(str(img))
                break

        # Positions
        pos_file = spatial / "tissue_positions_list.csv"
        if not pos_file.exists():
            pos_file = spatial / "tissue_positions.csv"
        if not pos_file.exists():
            self.update_status("Error: no tissue_positions file found")
            return

        df = pd.read_csv(
            pos_file, header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pixel_row", "pixel_col"],
        )

        # Scale factors
        scale = 1.0
        sf_file = spatial / "scalefactors_json.json"
        if sf_file.exists():
            with open(sf_file) as f:
                sf = json.load(f)
            scale = sf.get("tissue_hires_scalef", sf.get("tissue_lowres_scalef", 1.0))

        df["x"] = df["pixel_col"] * scale
        df["y"] = df["pixel_row"] * scale
        df = df[df["in_tissue"] == 1].reset_index(drop=True)

        self.canvas.set_spots(df, "x", "y")
        self.combo_color.clear()
        self.combo_color.addItems(["(none)", "array_row", "array_col"])
        self.canvas.fit_to_view()
        self.update_status(f"Loaded Visium: {len(df)} spots")

    def _load_merfish(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select MERFISH cell metadata CSV", "", "CSV files (*.csv)",
        )
        if not path:
            return

        df = pd.read_csv(path)

        # Try tissue image in same directory
        folder = Path(path).parent
        for name in ("tissue_image.png", "tissue.png", "background.png"):
            img = folder / name
            if img.exists():
                self.canvas.set_tissue_image(str(img))
                break

        # Find coordinate columns
        x_col = next((c for c in df.columns if c.lower() in ("x", "center_x", "x_coord")), None)
        y_col = next((c for c in df.columns if c.lower() in ("y", "center_y", "y_coord")), None)
        if not (x_col and y_col):
            self.update_status("Error: could not find x/y coordinate columns")
            return

        self.canvas.set_spots(df, x_col, y_col)

        options = ["(none)"]
        if "cell_type" in df.columns:
            options.append("cell_type")
        numeric = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in (x_col, y_col, "cell_id")
        ]
        options.extend(numeric)
        self.combo_color.clear()
        self.combo_color.addItems(options)

        self.canvas.fit_to_view()
        self.update_status(f"Loaded MERFISH: {len(df)} cells, {len(numeric)} genes")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Request OpenGL compatibility profile globally
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 0)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    viewer = SpatialViewer()
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()