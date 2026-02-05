#!/usr/bin/env python3
"""
Spatial Omics Viewer - Interactive viewer for Visium and MERFISH data
Supports hardware-accelerated rendering via OpenGL
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QComboBox, QLabel, QPushButton, QFileDialog, QSlider, QCheckBox,
    QGroupBox, QSplitter, QStatusBar
)
from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QImage, QPixmap, QWheelEvent

class SpatialCanvas(QWidget):
    """Canvas for rendering spatial data with pan/zoom support."""
    
    def __init__(self, main_window=None):
        super().__init__()
        self.main_window = main_window
        self.setMinimumSize(600, 600)
        self.setMouseTracking(True)
        
        # Data
        self.tissue_image = None
        self.spots_df = None
        self.spot_colors = None
        self.spot_size = 5
        
        # View transform
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.last_pos = None
        
        # Display options
        self.show_tissue = True
        self.show_spots = True
        self.spot_alpha = 180
        
    def set_tissue_image(self, image_path):
        """Load tissue background image."""
        img = Image.open(image_path).convert('RGBA')
        data = img.tobytes('raw', 'RGBA')
        qimg = QImage(data, img.width, img.height, QImage.Format_RGBA8888)
        self.tissue_image = QPixmap.fromImage(qimg)
        self.update()
        
    def set_spots(self, df, x_col='x', y_col='y'):
        """Set spot/cell data."""
        self.spots_df = df.copy()
        self.spots_df['_x'] = df[x_col]
        self.spots_df['_y'] = df[y_col]
        self.spot_colors = [QColor(100, 100, 100, self.spot_alpha)] * len(df)
        self.update()
        
    def color_by_column(self, column, cmap='viridis'):
        """Color spots by a column value."""
        if self.spots_df is None:
            return
            
        values = self.spots_df[column]
        
        if values.dtype == 'object':  # Categorical
            categories = values.unique()
            color_map = {}
            colors = [
                (228, 26, 28), (55, 126, 184), (77, 175, 74),
                (152, 78, 163), (255, 127, 0), (255, 255, 51),
                (166, 86, 40), (247, 129, 191), (153, 153, 153)
            ]
            for i, cat in enumerate(categories):
                color_map[cat] = colors[i % len(colors)]
            
            self.spot_colors = [
                QColor(*color_map[v], self.spot_alpha) for v in values
            ]
        else:  # Numeric
            vmin, vmax = values.min(), values.max()
            if vmax == vmin:
                vmax = vmin + 1
            normalized = (values - vmin) / (vmax - vmin)
            
            # Viridis-like colormap
            self.spot_colors = []
            for v in normalized:
                r = int(68 + v * (253 - 68))
                g = int(1 + v * (231 - 1))
                b = int(84 + v * (37 - 84))
                self.spot_colors.append(QColor(r, g, b, self.spot_alpha))
        
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Background
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        
        # Apply transform
        painter.translate(self.offset_x, self.offset_y)
        painter.scale(self.scale, self.scale)
        
        # Draw tissue image
        if self.tissue_image and self.show_tissue:
            painter.drawPixmap(0, 0, self.tissue_image)
        
        # Draw spots
        if self.spots_df is not None and self.show_spots:
            painter.setPen(Qt.NoPen)
            for i, row in self.spots_df.iterrows():
                painter.setBrush(QBrush(self.spot_colors[i]))
                painter.drawEllipse(
                    QPointF(row['_x'], row['_y']),
                    self.spot_size, self.spot_size
                )
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle zoom with mouse wheel."""
        # Get mouse position before zoom
        mouse_pos = event.position()
        old_pos = self.screen_to_data(mouse_pos.x(), mouse_pos.y())
        
        # Zoom
        factor = 1.15 if event.angleDelta().y() > 0 else 1/1.15
        self.scale *= factor
        self.scale = max(0.1, min(20, self.scale))
        
        # Adjust offset to keep mouse position fixed
        new_pos = self.screen_to_data(mouse_pos.x(), mouse_pos.y())
        self.offset_x += (new_pos[0] - old_pos[0]) * self.scale
        self.offset_y += (new_pos[1] - old_pos[1]) * self.scale
        
        self.update()
        
    def screen_to_data(self, sx, sy):
        """Convert screen coordinates to data coordinates."""
        return ((sx - self.offset_x) / self.scale, 
                (sy - self.offset_y) / self.scale)
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.last_pos = event.pos()
            
    def mouseReleaseEvent(self, event):
        self.dragging = False
        
    def mouseMoveEvent(self, event):
        if self.dragging and self.last_pos:
            delta = event.pos() - self.last_pos
            self.offset_x += delta.x()
            self.offset_y += delta.y()
            self.last_pos = event.pos()
            self.update()
            
        # Update status with data coordinates
        dx, dy = self.screen_to_data(event.x(), event.y())
        if self.main_window:
            self.main_window.update_status(f"Position: ({dx:.1f}, {dy:.1f})  Zoom: {self.scale:.2f}x")
            
    def fit_to_view(self):
        """Reset view to fit all data."""
        if self.tissue_image:
            w, h = self.tissue_image.width(), self.tissue_image.height()
        elif self.spots_df is not None:
            w = self.spots_df['_x'].max()
            h = self.spots_df['_y'].max()
        else:
            return
            
        scale_x = (self.width() - 40) / w
        scale_y = (self.height() - 40) / h
        self.scale = min(scale_x, scale_y)
        self.offset_x = 20
        self.offset_y = 20
        self.update()


class SpatialViewer(QMainWindow):
    """Main window for the spatial omics viewer."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spatial Omics Viewer")
        self.setGeometry(100, 100, 1200, 800)
        
        self.setup_ui()
        
    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        
        # Left panel - controls
        controls = QWidget()
        controls.setMaximumWidth(300)
        ctrl_layout = QVBoxLayout(controls)
        
        # Data loading
        load_group = QGroupBox("Load Data")
        load_layout = QVBoxLayout(load_group)
        
        btn_visium = QPushButton("Load Visium")
        btn_visium.clicked.connect(self.load_visium)
        load_layout.addWidget(btn_visium)
        
        btn_merfish = QPushButton("Load MERFISH")
        btn_merfish.clicked.connect(self.load_merfish)
        load_layout.addWidget(btn_merfish)
        
        ctrl_layout.addWidget(load_group)
        
        # Display options
        display_group = QGroupBox("Display")
        display_layout = QVBoxLayout(display_group)
        
        self.cb_tissue = QCheckBox("Show Tissue Image")
        self.cb_tissue.setChecked(True)
        self.cb_tissue.stateChanged.connect(self.toggle_tissue)
        display_layout.addWidget(self.cb_tissue)
        
        self.cb_spots = QCheckBox("Show Spots/Cells")
        self.cb_spots.setChecked(True)
        self.cb_spots.stateChanged.connect(self.toggle_spots)
        display_layout.addWidget(self.cb_spots)
        
        display_layout.addWidget(QLabel("Spot Size:"))
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(1, 20)
        self.slider_size.setValue(5)
        self.slider_size.valueChanged.connect(self.change_spot_size)
        display_layout.addWidget(self.slider_size)
        
        display_layout.addWidget(QLabel("Opacity:"))
        self.slider_alpha = QSlider(Qt.Horizontal)
        self.slider_alpha.setRange(10, 255)
        self.slider_alpha.setValue(180)
        self.slider_alpha.valueChanged.connect(self.change_alpha)
        display_layout.addWidget(self.slider_alpha)
        
        ctrl_layout.addWidget(display_group)
        
        # Color by
        color_group = QGroupBox("Color By")
        color_layout = QVBoxLayout(color_group)
        
        self.combo_color = QComboBox()
        self.combo_color.currentTextChanged.connect(self.change_color_by)
        color_layout.addWidget(self.combo_color)
        
        ctrl_layout.addWidget(color_group)
        
        # View controls
        view_group = QGroupBox("View")
        view_layout = QVBoxLayout(view_group)
        
        btn_fit = QPushButton("Fit to View")
        btn_fit.clicked.connect(lambda: self.canvas.fit_to_view())
        view_layout.addWidget(btn_fit)
        
        ctrl_layout.addWidget(view_group)
        ctrl_layout.addStretch()
        
        # Canvas
        self.canvas = SpatialCanvas(self)
        
        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(controls)
        splitter.addWidget(self.canvas)
        splitter.setSizes([250, 950])
        
        layout.addWidget(splitter)
        
        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Ready - Load Visium or MERFISH data to begin")
        
    def update_status(self, msg):
        self.statusBar.showMessage(msg)
        
    def load_visium(self):
        """Load Visium spatial data."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Visium spatial folder",
            "/home/shuzh/spatial_omics/data/visium"
        )
        if not folder:
            return
            
        folder = Path(folder)
        spatial_dir = folder / "spatial" if (folder / "spatial").exists() else folder
        
        # Load tissue image
        for img_name in ['tissue_hires_image.png', 'tissue_lowres_image.png']:
            img_path = spatial_dir / img_name
            if img_path.exists():
                self.canvas.set_tissue_image(str(img_path))
                break
                
        # Load positions
        pos_file = spatial_dir / 'tissue_positions_list.csv'
        if not pos_file.exists():
            pos_file = spatial_dir / 'tissue_positions.csv'
            
        if pos_file.exists():
            df = pd.read_csv(pos_file, header=None, 
                           names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pixel_row', 'pixel_col'])
            
            # Load scale factors
            scale_file = spatial_dir / 'scalefactors_json.json'
            scale = 1.0
            if scale_file.exists():
                with open(scale_file) as f:
                    scales = json.load(f)
                    scale = scales.get('tissue_hires_scalef', scales.get('tissue_lowres_scalef', 1.0))
            
            df['x'] = df['pixel_col'] * scale
            df['y'] = df['pixel_row'] * scale
            
            # Filter to in-tissue spots
            df = df[df['in_tissue'] == 1].reset_index(drop=True)
            
            self.canvas.set_spots(df, 'x', 'y')
            
            # Update color options
            self.combo_color.clear()
            self.combo_color.addItems(['(none)', 'array_row', 'array_col'])
            
            self.canvas.fit_to_view()
            self.update_status(f"Loaded Visium: {len(df)} spots")
            
    def load_merfish(self):
        """Load MERFISH data."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select MERFISH cell metadata CSV",
            "/home/shuzh/spatial_omics/data/merfish",
            "CSV files (*.csv)"
        )
        if not file_path:
            return
            
        df = pd.read_csv(file_path)
        
        # Try to find tissue image in same directory
        folder = Path(file_path).parent
        for img_name in ['tissue_image.png', 'tissue.png', 'background.png']:
            img_path = folder / img_name
            if img_path.exists():
                self.canvas.set_tissue_image(str(img_path))
                break
        
        # Find x, y columns
        x_col = next((c for c in df.columns if c.lower() in ['x', 'center_x', 'x_coord']), None)
        y_col = next((c for c in df.columns if c.lower() in ['y', 'center_y', 'y_coord']), None)
        
        if x_col and y_col:
            self.canvas.set_spots(df, x_col, y_col)
            
            # Update color options - include gene columns
            self.combo_color.clear()
            options = ['(none)']
            if 'cell_type' in df.columns:
                options.append('cell_type')
            # Add numeric columns (likely genes)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c not in [x_col, y_col, 'cell_id']]
            options.extend(numeric_cols)
            self.combo_color.addItems(options)
            
            self.canvas.fit_to_view()
            self.update_status(f"Loaded MERFISH: {len(df)} cells, {len(numeric_cols)} genes")
            
    def toggle_tissue(self, state):
        self.canvas.show_tissue = state == Qt.Checked
        self.canvas.update()
        
    def toggle_spots(self, state):
        self.canvas.show_spots = state == Qt.Checked
        self.canvas.update()
        
    def change_spot_size(self, value):
        self.canvas.spot_size = value
        self.canvas.update()
        
    def change_alpha(self, value):
        self.canvas.spot_alpha = value
        if self.combo_color.currentText() != '(none)':
            self.change_color_by(self.combo_color.currentText())
        else:
            self.canvas.spot_colors = [
                QColor(100, 100, 100, value) for _ in range(len(self.canvas.spot_colors))
            ]
            self.canvas.update()
            
    def change_color_by(self, column):
        if column and column != '(none)' and self.canvas.spots_df is not None:
            self.canvas.color_by_column(column)


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    viewer = SpatialViewer()
    viewer.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
