"""Sensor configuration (env EVIREST_SENSOR = s2 | l7). SWIR targets are always the last two bands,
NIR the band before them, red at index 2; guidance bands are all bands before the SWIR pair."""
import os

SENSOR = os.environ.get("EVIREST_SENSOR", "s2")
if SENSOR == "s2":
    BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
    RAW_DIR = "raw"
    SUFFIX = ""
elif SENSOR == "l7":
    BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
    RAW_DIR = "raw_l7"
    SUFFIX = "_l7"
elif SENSOR in ("modis", "modis_aqua", "modis_aquax"):
    # MODIS 500 m: b3 blue, b4 green, b1 red, b5 1.24 um, b2 NIR, b6 1.64 um (Aqua dead detectors), b7 2.13 um
    BANDS = ["b03", "b04", "b01", "b05", "b02", "b06", "b07"]
    RAW_DIR = "raw_modis"
    # caches: modis = Terra; modis_aqua = genuine Aqua product (b6 dead detectors unavailable, never targets);
    # modis_aquax = Aqua inputs with Terra b6 placed at dead-detector pixels as an independent reference only
    SUFFIX = {"modis": "_modis", "modis_aqua": "_modisaqua", "modis_aquax": "_modisaquax"}[SENSOR]
else:
    raise ValueError(SENSOR)
INDEX_SUFFIX = "_modis" if SENSOR.startswith("modis") else SUFFIX  # chip index, band stats, global ref
NB = len(BANDS)
SWIR = [NB - 2, NB - 1]
NIR = NB - 3
RED = 2
GUIDE = list(range(NB - 2))
