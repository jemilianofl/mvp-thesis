import sys, glob, os, shutil, pandas as pd
src, dst, corte = sys.argv[1], sys.argv[2], pd.Timestamp(sys.argv[3])
shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
for f in glob.glob(f"{dst}/v2/opticas/*.parquet") + glob.glob(f"{dst}/v2/radar/*.parquet") + [f"{dst}/v2/clima/clima_diario_estaciones.parquet"]:
    d = pd.read_parquet(f); d = d[pd.to_datetime(d.FECHA) <= corte]
    if d.empty: os.remove(f)
    else: d.to_parquet(f, index=False)
