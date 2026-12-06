# Hackathon IA PUCP - 2026

Spatial downscaling meteorológico (GFS ~27 km → WRF 3 km) sobre la Cordillera Blanca, Áncash, Perú.

## Uso en Google Colab

1. Montar Google Drive donde están los datos (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`).
2. Clonar este repositorio (o hacer `git pull` si ya existe):

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/<TU_USUARIO>/<TU_REPO>.git /content/repo
%cd /content/repo
```

Para actualizar en siguientes iteraciones:
```python
%cd /content/repo
!git pull
```

3. Abrir o ejecutar `01_eda_y_alineacion.ipynb` pasando `DATA_DIR = '/content/drive/MyDrive/hackathon-ia-pucp-2026'`.
