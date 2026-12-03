"""Helpers for running SFUMATO on H&E foundation-model embeddings (see ../README.md).

Modules
-------
config      load the JSON configuration, resolve paths, convert 1-based cluster IDs
geometry    H&E <-> Xenium coordinates, tile geometry, transcript rectangle
slide_io    lossless OME-TIFF -> pyramidal TIFF copy readable by OpenSlide
extraction  tile grid, tile reading/resizing and encoder inputs (GPU environment only)
sfumato_bgm SFUMATO shared-BGM step on tile embeddings, calling SFUMATO's own functions
kernel      posterior aggregation on the 64-px subtile grid and SFUMATO colour mixing
masks       projection to Xenium pixels, semantic masks, agreement categories
"""
