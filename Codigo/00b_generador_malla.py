"""
00b - Malla hexagonal recortada al polígono de la Península de Yucatán.

Antes la malla cubría el rectángulo -92.5..-86.5 / 17.5..21.6 completo (7 638 celdas),
lo que incluía mar, Tabasco, Chiapas, el Petén y Belice. Ahora:

  1. Se carga el límite de la península (Campeche + Yucatán + Quintana Roo) con
     `limite_peninsula()`, en este orden de preferencia:
       a) Datos/01_Crudos/limite_peninsula.geojson (si ya existe; viene en el repositorio)
       b) Marco Geoestadístico de INEGI: Datos/01_Crudos/marco_geoestadistico/00ent.shp
          (entidades 04, 23 y 31), si se coloca ahí la capa oficial
       c) Natural Earth 1:10m (admin-1), descargado de GitHub
  2. Se genera el mismo panal de siempre (mismo origen, radio y numeración HEX_n),
     para que los identificadores coincidan con las descargas de GEE ya hechas.
     El panal se extiende un anillo de celdas para cubrir la costa norte (21.6° N) y
     esas celdas nuevas reciben identificadores a partir de HEX_7638.
  3. Se conservan sólo las celdas que tocan tierra y cada celda se RECORTA a la línea
     de costa: así el NDVI de una celda costera no se promedia con píxeles de mar.
     Se descartan celdas con menos de FRAC_TIERRA_MIN de su área en tierra.

Salida: Datos/01_Crudos/malla_regional_yucatan.geojson con ID_POLIGONO, FRAC_TIERRA,
AREA_KM2 y ESTADO (entidad que contiene el centroide).
"""
import math
import os
import warnings

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon

warnings.filterwarnings("ignore")

DIR_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_CRUDOS = os.path.abspath(os.path.join(DIR_BASE, "..", "Datos", "01_Crudos"))
RUTA_LIMITE = os.path.join(DIR_CRUDOS, "limite_peninsula.geojson")
RUTA_INEGI_ENT = os.path.join(DIR_CRUDOS, "marco_geoestadistico", "00ent.shp")
RUTA_MALLA = os.path.join(DIR_CRUDOS, "malla_regional_yucatan.geojson")
URL_NATURAL_EARTH = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
                     "geojson/ne_10m_admin_1_states_provinces.geojson")

ENTIDADES = {"04": "Campeche", "31": "Yucatán", "23": "Quintana Roo"}
CRS_AREA = 6372                 # Cónica Conforme de Lambert de INEGI (México), para áreas en m2
FRAC_TIERRA_MIN = 0.10          # celdas con menos del 10 % de tierra se descartan
SIMPLIFICAR_GRADOS = 0.0005     # ~50 m; reduce vértices sin cambiar la forma de la costa


def _a_poligonos(geom):
    """Deja sólo partes poligonales (el recorte puede producir líneas o puntos sueltos)."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    partes = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    return MultiPolygon(partes) if partes else None


def limite_peninsula(forzar=False):
    """GeoDataFrame con una fila por entidad (columna ESTADO), en EPSG:4326."""
    if os.path.exists(RUTA_LIMITE) and not forzar:
        return gpd.read_file(RUTA_LIMITE).to_crs(4326)

    if os.path.exists(RUTA_INEGI_ENT):
        print("   ► Límite desde el Marco Geoestadístico de INEGI")
        ent = gpd.read_file(RUTA_INEGI_ENT)
        ent = ent[ent["CVE_ENT"].astype(str).str.zfill(2).isin(ENTIDADES)].copy()
        ent["ESTADO"] = ent["CVE_ENT"].astype(str).str.zfill(2).map(ENTIDADES)
        fuente = "INEGI, Marco Geoestadístico (00ent)"
    else:
        print("   ► Límite desde Natural Earth 1:10m (no se encontró la capa de INEGI)")
        ne = gpd.read_file(URL_NATURAL_EARTH)
        ent = ne[(ne["adm0_a3"] == "MEX") & (ne["iso_3166_2"].isin(["MX-CAM", "MX-YUC", "MX-ROO"]))].copy()
        ent["ESTADO"] = ent["iso_3166_2"].map({"MX-CAM": "Campeche", "MX-YUC": "Yucatán", "MX-ROO": "Quintana Roo"})
        fuente = "Natural Earth 1:10m admin-1 (dominio público)"

    ent = ent.to_crs(4326)[["ESTADO", "geometry"]].dissolve("ESTADO").reset_index()
    ent["geometry"] = ent.geometry.simplify(SIMPLIFICAR_GRADOS, preserve_topology=True).buffer(0)
    ent["FUENTE"] = fuente
    os.makedirs(DIR_CRUDOS, exist_ok=True)
    ent.to_file(RUTA_LIMITE, driver="GeoJSON")
    print(f"   ► Límite guardado en {RUTA_LIMITE}")
    return ent


class GeneradorHexagonosPeninsula:
    # Parámetros originales del panal: NO cambiarlos o cambian los identificadores HEX_n
    XMIN, YMIN, XMAX, YMAX = -92.5, 17.5, -86.5, 21.6
    RADIO = 0.035               # grados (~3.5 km)

    def __init__(self):
        self.dx = 1.5 * self.RADIO
        self.dy = math.sqrt(3) * self.RADIO
        self.cols = int((self.XMAX - self.XMIN) / self.dx)      # 114
        self.rows = int((self.YMAX - self.YMIN) / self.dy)      # 67

    def hexagono(self, x, y):
        return Polygon([(x + self.RADIO * math.cos(math.radians(60 * i)),
                         y + self.RADIO * math.sin(math.radians(60 * i))) for i in range(6)])

    def panal(self, anillo=1):
        """Panal original (ids col*rows+row) más `anillo` celdas extra por lado con ids nuevos."""
        ids, geoms, extra = [], [], self.cols * self.rows
        for col in range(-anillo, self.cols + anillo):
            for row in range(-anillo, self.rows + anillo + 1):
                x = self.XMIN + col * self.dx
                y = self.YMIN + row * self.dy + (self.dy / 2 if col % 2 == 1 else 0)
                if 0 <= col < self.cols and 0 <= row < self.rows:
                    n = col * self.rows + row
                else:
                    n, extra = extra, extra + 1
                ids.append(f"HEX_{n}")
                geoms.append(self.hexagono(x, y))
        return gpd.GeoDataFrame({"ID_POLIGONO": ids}, geometry=geoms, crs=4326)

    def generar_malla(self):
        print("Generando malla hexagonal recortada a la Península de Yucatán...")
        limite = limite_peninsula()
        tierra = limite.union_all() if hasattr(limite, "union_all") else limite.unary_union

        hexes = self.panal()
        hexes = hexes[hexes.intersects(tierra)].copy()
        area_hex = hexes.to_crs(CRS_AREA).area
        hexes["geometry"] = hexes.geometry.intersection(tierra).apply(_a_poligonos)
        hexes = hexes[hexes.geometry.notna()].copy()
        hexes["AREA_KM2"] = hexes.to_crs(CRS_AREA).area / 1e6
        hexes["FRAC_TIERRA"] = (hexes["AREA_KM2"] * 1e6 / area_hex.loc[hexes.index]).clip(upper=1).round(4)
        hexes = hexes[hexes["FRAC_TIERRA"] >= FRAC_TIERRA_MIN].copy()

        cent = gpd.GeoDataFrame(hexes[["ID_POLIGONO"]], geometry=hexes.to_crs(CRS_AREA).centroid.to_crs(4326))
        cent = gpd.sjoin_nearest(cent, limite[["ESTADO", "geometry"]], how="left").drop_duplicates("ID_POLIGONO")
        hexes = hexes.merge(cent[["ID_POLIGONO", "ESTADO"]], on="ID_POLIGONO", how="left")
        hexes["AREA_KM2"] = hexes["AREA_KM2"].round(3)

        hexes = hexes[["ID_POLIGONO", "ESTADO", "AREA_KM2", "FRAC_TIERRA", "geometry"]]
        hexes.to_file(RUTA_MALLA, driver="GeoJSON")
        area_lim = limite.to_crs(CRS_AREA).area.sum() / 1e6
        print(f"   ► {len(hexes):,} celdas (antes {self.cols * self.rows:,} en el rectángulo)")
        print(f"   ► Área cubierta: {hexes['AREA_KM2'].sum():,.0f} km2 de {area_lim:,.0f} km2 de la península")
        print(hexes["ESTADO"].value_counts().to_string())
        print(f"✅ Malla exportada a: {RUTA_MALLA}")
        self.figura(hexes, limite)
        return hexes

    def figura(self, hexes, limite):
        """Mapa de control: rectángulo anterior vs. malla recortada (para la tesis)."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from shapely.geometry import box
        except ImportError:
            return
        carpeta = os.path.join(DIR_CRUDOS, "reportes_metodologia")
        os.makedirs(carpeta, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 8))
        gpd.GeoSeries([box(self.XMIN, self.YMIN, self.XMAX, self.YMAX)], crs=4326).boundary.plot(
            ax=ax, color="#b30000", linestyle="--", linewidth=1.5, label="Rectángulo anterior")
        hexes.plot(ax=ax, column="ESTADO", categorical=True, legend=True, edgecolor="white", linewidth=0.2,
                   cmap="Set2", legend_kwds={"loc": "lower right", "title": "Entidad"})
        limite.boundary.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_title(f"Malla hexagonal recortada a la Península de Yucatán ({len(hexes):,} celdas)",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Longitud")
        ax.set_ylabel("Latitud")
        ruta = os.path.join(carpeta, "00c_Malla_Recortada_Peninsula.png")
        fig.savefig(ruta, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"   ► Figura de control: {ruta}")


if __name__ == "__main__":
    import sys
    if "--rehacer-limite" in sys.argv:
        limite_peninsula(forzar=True)
    GeneradorHexagonosPeninsula().generar_malla()
