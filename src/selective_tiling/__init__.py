"""Strategi selective tiling berbasis gate classifier untuk deteksi objek
berukuran kecil pada citra drone di edge device.

Studi kasus yang dipakai adalah deteksi sampah pada dataset UAVVaste. Modul di
sini dipanggil baik oleh skrip CLI di ``scripts/`` maupun notebook Colab.
"""

from selective_tiling import config

__all__ = ["config"]
