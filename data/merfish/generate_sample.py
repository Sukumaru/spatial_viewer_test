#!/usr/bin/env python3
"""Generate synthetic MERFISH-like data for testing the viewer."""

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

np.random.seed(42)

# Generate cell positions (simulating a tissue section)
n_cells = 5000
genes = ['EPCAM', 'VIM', 'CD45', 'CD3E', 'CD8A', 'FOXP3', 'CD68', 'COL1A1', 'ACTA2', 'PECAM1']

# Create clustered cell positions (simulating tissue structure)
centers = [(200, 200), (600, 200), (400, 500), (200, 600), (600, 600)]
cells_per_cluster = n_cells // len(centers)

x_coords, y_coords, cell_types = [], [], []
cluster_labels = []

cell_type_names = ['Epithelial', 'Fibroblast', 'Immune_T', 'Immune_Macro', 'Endothelial']

for i, (cx, cy) in enumerate(centers):
    n = cells_per_cluster + (n_cells % len(centers) if i == 0 else 0)
    x = np.random.normal(cx, 80, n)
    y = np.random.normal(cy, 80, n)
    x_coords.extend(x)
    y_coords.extend(y)
    cell_types.extend([cell_type_names[i]] * n)
    cluster_labels.extend([i] * n)

# Clip to image bounds
x_coords = np.clip(x_coords, 10, 790)
y_coords = np.clip(y_coords, 10, 790)

# Generate gene expression based on cell type
expression_data = {}
gene_patterns = {
    'EPCAM': [10, 0.5, 0.5, 0.5, 0.5],      # Epithelial marker
    'VIM': [1, 8, 1, 2, 2],                  # Fibroblast marker
    'CD45': [0.5, 0.5, 8, 8, 0.5],           # Pan-immune
    'CD3E': [0.2, 0.2, 10, 1, 0.2],          # T-cell marker
    'CD8A': [0.1, 0.1, 6, 0.5, 0.1],         # Cytotoxic T
    'FOXP3': [0.1, 0.1, 3, 0.2, 0.1],        # Treg marker
    'CD68': [0.2, 0.5, 1, 10, 0.3],          # Macrophage
    'COL1A1': [0.5, 10, 0.3, 1, 0.5],        # Collagen/Fibroblast
    'ACTA2': [0.3, 6, 0.2, 0.5, 2],          # Smooth muscle
    'PECAM1': [0.2, 0.3, 0.5, 0.5, 10],      # Endothelial
}

for gene in genes:
    expr = []
    for cluster in cluster_labels:
        mean_expr = gene_patterns[gene][cluster]
        expr.append(max(0, np.random.poisson(mean_expr)))
    expression_data[gene] = expr

# Create DataFrame
df = pd.DataFrame({
    'cell_id': [f'cell_{i}' for i in range(len(x_coords))],
    'x': x_coords,
    'y': y_coords,
    'cell_type': cell_types,
    **expression_data
})

df.to_csv('/home/shuzh/spatial_omics/data/merfish/cell_metadata.csv', index=False)
print(f"Generated {len(df)} cells with {len(genes)} genes")
print(df.head())

# Create a simple background tissue image
img_size = 800
img = Image.new('RGB', (img_size, img_size), color=(240, 230, 220))
draw = ImageDraw.Draw(img)

# Add some tissue-like structure
for cx, cy in centers:
    for _ in range(50):
        rx, ry = np.random.normal(0, 60, 2)
        r = np.random.randint(20, 60)
        color = tuple(np.random.randint(200, 245, 3))
        draw.ellipse([cx+rx-r, cy+ry-r, cx+rx+r, cy+ry+r], fill=color, outline=None)

img.save('/home/shuzh/spatial_omics/data/merfish/tissue_image.png')
print("Generated tissue background image")
