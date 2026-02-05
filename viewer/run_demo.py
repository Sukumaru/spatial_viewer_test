#!/usr/bin/env python3
"""Launch spatial viewer with sample data pre-loaded."""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer

from spatial_viewer import SpatialViewer

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    viewer = SpatialViewer()
    
    # Auto-load MERFISH sample data after window shows
    def load_sample():
        data_dir = Path('/home/shuzh/spatial_omics/data/merfish')
        csv_path = data_dir / 'cell_metadata.csv'
        img_path = data_dir / 'tissue_image.png'
        
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            viewer.canvas.set_tissue_image(str(img_path))
            viewer.canvas.set_spots(df, 'x', 'y')
            
            # Setup color options
            viewer.combo_color.clear()
            options = ['(none)', 'cell_type']
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c not in ['x', 'y']]
            options.extend(numeric_cols)
            viewer.combo_color.addItems(options)
            
            # Color by cell type by default
            viewer.combo_color.setCurrentText('cell_type')
            
            viewer.canvas.fit_to_view()
            viewer.update_status(f"Loaded MERFISH demo: {len(df)} cells, {len(numeric_cols)} genes")
            print(f"✓ Loaded {len(df)} cells with {len(numeric_cols)} genes")
            print("Controls: Mouse wheel = zoom, Left drag = pan")
            print("Use 'Color By' dropdown to visualize gene expression")
    
    viewer.show()
    QTimer.singleShot(100, load_sample)
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
