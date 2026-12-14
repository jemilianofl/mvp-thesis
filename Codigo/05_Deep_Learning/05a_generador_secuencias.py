import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

class GeneradorSecuenciasLSTM:
    def __init__(self):
        self.dir_base = os.path.dirname(os.path.abspath(__file__))
        self.dir_tensores = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "03_Model_Ready", "tensores_finales"))
        self.dir_etiquetas = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "04_Resultados", "baseline_ensamble"))
        self.dir_salida = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "05_Deep_Learning"))
        os.makedirs(self.dir_salida, exist_ok=True)
        
        self.features = ['NDVI', 'BSI', 'GCI', 'RADAR_VH', 'RADAR_VV', 'TMAX_MEDIAN', 'PRECIP_SUM_MES', 
                         'PRECIP_ACUM_3M', 'ESTRES_HIDRICO', 'ELEVACION', 'NDVI_WAVELET_DETALLE', 'PRECIP_WAVELET_DETALLE']
        self.ventana = 6

    def generar(self):
        print("\n🕰️ 1/4 Cargando 12 dimensiones físicas y frecuenciales (Memoria = 6 meses)...")
        archivos_x = glob.glob(os.path.join(self.dir_tensores, "*.parquet"))
        if not archivos_x:
            print("❌ No se encontraron tensores finales.")
            return False
            
        df_x = pd.concat([pd.read_parquet(f) for f in archivos_x], ignore_index=True)
        df_x['ID_POLIGONO'] = df_x['ID_POLIGONO'].astype(str)
        
        # SOLUCIÓN BLINDADA: Encontrar cualquier columna de fecha, estandarizar formato y nombrarla FECHA_COMUN
        col_fecha_x = [c for c in df_x.columns if 'FECHA' in c][0]
        df_x = df_x.rename(columns={col_fecha_x: 'FECHA_COMUN'})
        df_x['FECHA_COMUN'] = pd.to_datetime(df_x['FECHA_COMUN']).dt.strftime('%Y-%m')
        
        for col in self.features:
            if col not in df_x.columns:
                df_x[col] = 0.0
                
        df_x = df_x.fillna(0.0)

        print("🤖 2/4 Cargando etiquetas de anomalías del Ensamble...")
        archivos_y = glob.glob(os.path.join(self.dir_etiquetas, "*.parquet"))
        if not archivos_y:
            df_y = df_x[['ID_POLIGONO', 'FECHA_COMUN']].copy()
            df_y['ANOMALIA_ENSAMBLE'] = 0
        else:
            df_y = pd.concat([pd.read_parquet(f) for f in archivos_y], ignore_index=True)
            df_y['ID_POLIGONO'] = df_y['ID_POLIGONO'].astype(str)
            
            # Aplicar la misma estandarización a la tabla Y
            col_fecha_y = [c for c in df_y.columns if 'FECHA' in c][0]
            df_y = df_y.rename(columns={col_fecha_y: 'FECHA_COMUN'})
            df_y['FECHA_COMUN'] = pd.to_datetime(df_y['FECHA_COMUN']).dt.strftime('%Y-%m')

        print("🔄 3/4 Alineando series temporales X-Y...")
        # Al usar 'on' en lugar de left/right, Pandas fusiona la columna limpiamente sin sufijos
        df_merged = pd.merge(df_x, df_y, on=['ID_POLIGONO', 'FECHA_COMUN'], how='inner')
        
        if df_merged.empty:
            print("❌ El cruce de datos resultó vacío. Abortando generador.")
            return False
            
        faltantes = [c for c in self.features if c not in df_merged.columns]
        if faltantes:
            for f in faltantes: df_merged[f] = 0.0

        print(f"📦 4/4 Empaquetando tensores 3D (Ventana: {self.ventana} pasos)...")
        X, Y = [], []
        
        # Ahora sí, ordenamos por la llave maestra segura
        df_merged = df_merged.sort_values(by=['ID_POLIGONO', 'FECHA_COMUN'])
        
        for _, df_pol in tqdm(df_merged.groupby('ID_POLIGONO'), desc="Construyendo Secuencias"):
            valores = df_pol[self.features].values
            etiquetas = df_pol['ANOMALIA_ENSAMBLE'].values if 'ANOMALIA_ENSAMBLE' in df_pol.columns else np.zeros(len(df_pol))
            
            for i in range(len(valores)):
                if i + 1 >= self.ventana:
                    secuencia = valores[i + 1 - self.ventana : i + 1]
                else:
                    padding = np.repeat([valores[0]], self.ventana - (i + 1), axis=0)
                    secuencia = np.vstack((padding, valores[:i + 1]))
                    
                X.append(secuencia)
                Y.append(etiquetas[i])

        X_array = np.array(X, dtype=np.float32)
        Y_array = np.array(Y, dtype=np.int32)
        
        np.save(os.path.join(self.dir_salida, "X_train_lstm.npy"), X_array)
        np.save(os.path.join(self.dir_salida, "y_train_lstm.npy"), Y_array)
        
        print(f"✅ Generación completada. Tensor X: {X_array.shape} | Tensor Y: {Y_array.shape}")
        return True

if __name__ == "__main__":
    GeneradorSecuenciasLSTM().generar()