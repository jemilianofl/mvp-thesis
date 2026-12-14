import glob
import os
import warnings
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import ee
import geopandas as gpd
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

class EarthEnginePipeline:
    def __init__(self):
        self.project_id = "flash-physics-471715-s8"
        try:
            ee.Initialize(project=self.project_id)
            print("🌍 Google Earth Engine inicializado correctamente.")
        except Exception:
            print("Autenticando en Google Earth Engine...")
            ee.Authenticate(auth_mode='localhost')
            ee.Initialize(project=self.project_id)
        
        self.dir_base = os.path.dirname(os.path.abspath(__file__))
        self.ruta_malla = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "01_Crudos", "malla_regional_yucatan.geojson"))
        self.dir_salida = os.path.abspath(os.path.join(self.dir_base, "..", "..", "Datos", "02_Procesados", "gee_parquet"))
        os.makedirs(self.dir_salida, exist_ok=True)
        
        # 1. MODO REANUDACIÓN: No borramos nada. Continuamos donde se quedó.
        print("🔄 Modo Reanudación Activado. Protegiendo descargas anteriores...")
        
        # Bajamos la concurrencia para evitar bloqueos por cuota de API
        self.max_workers = 3 

    def _calcular_indices_landsat(self, image):
        ndvi = image.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
        bsi = image.expression(
            '((B6 + B4) - (B5 + B2)) / ((B6 + B4) + (B5 + B2))', {
                'B6': image.select('SR_B6'), 'B4': image.select('SR_B4'),
                'B5': image.select('SR_B5'), 'B2': image.select('SR_B2')
            }).rename('BSI')
        gci = image.expression(
            '(B5 / B3) - 1', {
                'B5': image.select('SR_B5'), 'B3': image.select('SR_B3')
            }).rename('GCI')
        return image.addBands([ndvi, bsi, gci])

    def extraer_datos_lote(self, batch_df, lote_id):
        # 2. IGNORAR LO YA DESCARGADO
        poligonos_pendientes = []
        for _, row in batch_df.iterrows():
            ruta_pq = os.path.join(self.dir_salida, f"gee_poligono_{row['ID_POLIGONO']}.parquet")
            if not os.path.exists(ruta_pq):
                poligonos_pendientes.append(row)
                
        if not poligonos_pendientes:
            return True # Este lote ya estaba 100% descargado

        df_pendientes = pd.DataFrame(poligonos_pendientes)
        
        # 3. TOLERANCIA A FALLOS (Hasta 3 intentos por lote si Google se desconecta)
        intentos = 3
        for intento in range(intentos):
            try:
                features = []
                for _, row in df_pendientes.iterrows():
                    pol_id = str(row['ID_POLIGONO'])
                    coords = list(row.geometry.exterior.coords)
                    features.append(ee.Feature(ee.Geometry.Polygon([coords]), {'ID_POLIGONO': pol_id}))
                
                ee_fc = ee.FeatureCollection(features)
                datos_historicos = []
                
                for anio in range(2017, 2027):
                    meses_fin = 11 if anio == 2026 else 13
                    for mes in range(1, meses_fin):
                        fecha_inicio_mes = f"{anio}-{mes:02d}-01"
                        mes_siguiente = mes + 1 if mes < 12 else 1
                        anio_siguiente = anio if mes < 12 else anio + 1
                        fecha_fin_mes = f"{anio_siguiente}-{mes_siguiente:02d}-01"
                        
                        landsat = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
                                   .filterBounds(ee_fc)
                                   .filterDate(fecha_inicio_mes, fecha_fin_mes)
                                   .filter(ee.Filter.lt('CLOUD_COVER', 40))
                                   .map(self._calcular_indices_landsat))
                        
                        try:
                            img_landsat = landsat.median()
                            stats = img_landsat.select(['NDVI', 'BSI', 'GCI']).reduceRegions(
                                collection=ee_fc, reducer=ee.Reducer.mean(), scale=30
                            )
                            
                            resultados = stats.getInfo().get('features', [])
                            df_mes = pd.DataFrame([f['properties'] for f in resultados])
                            
                            if not df_mes.empty:
                                df_mes['FECHA_MES'] = f"{anio}-{mes:02d}"
                                datos_historicos.append(df_mes)
                        except Exception:
                            # Ignorar meses donde literalmente hubo nubes perpetuas o fallos de sensor
                            pass
                            
                if datos_historicos:
                    df_lote = pd.concat(datos_historicos, ignore_index=True)
                    for pol_id, df_pol in df_lote.groupby('ID_POLIGONO'):
                        ruta_pq = os.path.join(self.dir_salida, f"gee_poligono_{pol_id}.parquet")
                        df_pol.to_parquet(ruta_pq, index=False)
                return True
            
            except Exception as e:
                if intento < intentos - 1:
                    time.sleep(5) # Descansar y reintentar si GEE tira error
                else:
                    return False
        return False

    def procesar_lote_masivo(self):
        print("\n🛰️ [ETAPA 1] Descarga Histórica Masiva de GEE (2017-2026)...")
        gdf = gpd.read_file(self.ruta_malla)
        if 'ID_POLIGONO' not in gdf.columns:
            gdf['ID_POLIGONO'] = gdf.index.astype(str)
            
        # 4. MICRO-LOTES: De 20 en 20 para evitar el 'User memory limit exceeded'
        lotes = [gdf.iloc[i:i + 20] for i in range(0, len(gdf), 20)]
        print(f"   ► Procesando {len(gdf)} cuadrantes en {len(lotes)} lotes pequeños.")
        
        exitos = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futuros = {executor.submit(self.extraer_datos_lote, lote, idx): idx for idx, lote in enumerate(lotes)}
            for fut in tqdm(as_completed(futuros), total=len(lotes), desc="Descargando Historia"):
                if fut.result(): exitos += 1
                
        print(f"\n   ✅ Extracción histórica finalizada. Lotes exitosos: {exitos}/{len(lotes)}.")

    def ejecutar(self):
        self.procesar_lote_masivo()

if __name__ == "__main__":
    pipeline = EarthEnginePipeline()
    pipeline.ejecutar()