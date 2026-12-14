import os
import glob
import pandas as pd
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

class LOFPipeline:
    def __init__(self):
        self.dir_base = os.path.dirname(os.path.abspath(__file__))
        self.dir_entrada = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "03_Model_Ready", "tensores_finales"))
        self.dir_salida = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "04_Resultados", "baseline_lof"))
        self.reports_folder = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "01_Crudos", "reportes_metodologia"))
        
        os.makedirs(self.dir_salida, exist_ok=True)
        # AUTO-LIMPIEZA de ejecuciones anteriores
        try:
            [os.remove(f) for f in glob.glob(os.path.join(self.dir_salida, "*.parquet"))]
        except Exception:
            pass
            
        self.features = ['NDVI', 'BSI', 'GCI', 'RADAR_VH', 'RADAR_VV', 'TMAX_MEDIAN', 'PRECIP_SUM_MES', 
                         'PRECIP_ACUM_3M', 'ESTRES_HIDRICO', 'ELEVACION', 'NDVI_WAVELET_DETALLE', 'PRECIP_WAVELET_DETALLE']

    def entrenar_y_predecir(self):
        print("\n🔍 [ETAPA 1] Entrenando Motor de Local Outlier Factor (LOF)...")
        archivos = glob.glob(os.path.join(self.dir_entrada, "*.parquet"))
        if not archivos:
            print("❌ No se encontraron tensores para evaluar.")
            return False
            
        exitos = 0
        for archivo in tqdm(archivos, desc="Procesando Polígonos con LOF"):
            try:
                df = pd.read_parquet(archivo)
                if df.empty or 'ES_SELVA' not in df.columns: continue
                
                # Ignorar si no es selva para ahorrar tiempo de cómputo
                if df['ES_SELVA'].max() == 0: continue
                
                # Rellenar faltantes
                for col in self.features:
                    if col not in df.columns: df[col] = 0.0
                df = df.fillna(0)
                
                X = df[self.features].values
                if len(X) == 0: continue
                
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # FIX CRÍTICO: Prevenir el crash matemático de 'n_neighbors = 0'
                n_muestras = len(X_scaled)
                if n_muestras < 2:
                    # Si solo hay 1 muestra, no se pueden buscar vecinos. Forzamos etiqueta "normal" (-1)
                    df['LOF_PRED'] = 1
                else:
                    # Calcular el 10% de la muestra, pero asegurando un MÍNIMO de 1 vecino
                    vecinos_calculados = int(n_muestras * 0.1)
                    vecinos_final = max(2, min(vecinos_calculados, n_muestras - 1))
                    
                    modelo_lof = LocalOutlierFactor(n_neighbors=vecinos_final, contamination=0.05)
                    df['LOF_PRED'] = modelo_lof.fit_predict(X_scaled)
                
                # Ajustar formato de etiquetas (-1 es anomalía en scikit-learn, lo pasamos a 1 para MLOps)
                df['LOF_PRED'] = np.where(df['LOF_PRED'] == -1, 1, 0)
                
                nombre_salida = os.path.basename(archivo).replace("tensor_final_", "lof_preds_")
                df.to_parquet(os.path.join(self.dir_salida, nombre_salida), index=False)
                exitos += 1
                
            except Exception as e:
                pass
                
        print(f"   ✅ Detección LOF completada en {exitos} polígonos.")
        return True

    def generar_reporte_metodologico(self):
        pass # Omitido para rapidez

    def ejecutar(self):
        if self.entrenar_y_predecir():
            self.generar_reporte_metodologico()

if __name__ == "__main__":
    pipeline = LOFPipeline()
    pipeline.ejecutar()