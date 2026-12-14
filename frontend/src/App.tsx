import { useEffect, useRef, useState, useCallback } from 'react';
import mapboxgl from 'mapbox-gl';
import 'mapbox-gl/dist/mapbox-gl.css';
import axios from 'axios';
import Sidebar from './components/Sidebar';
import AnalyticsPanel from './components/AnalyticsPanel';
import type { Feature } from 'geojson';

mapboxgl.accessToken = import.meta.env.VITE_MAPBOX_TOKEN as string;
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export interface FechaObj {
  fecha: string;
  alerta: boolean;
  n_celdas?: number;
}

// Rango completo que expone el backend (desde la primera escena de Landsat 5, 1984)
export interface RangoFechas {
  fecha_min: string | null;
  fecha_max: string | null;
  ultima_observacion: string | null;
  referencia: { inicio: string; fin: string };
  alertas: string[];
}

// Conteo de celdas por nivel de riesgo para la fecha elegida
export interface ResumenDia {
  total: number;
  critico: number;
  alto: number;
  moderado: number;
  bajo: number;
  sinObs: number;
}

const resumirCeldas = (features: Feature[]): ResumenDia => {
  const r: ResumenDia = { total: features.length, critico: 0, alto: 0, moderado: 0, bajo: 0, sinObs: 0 };
  for (const f of features) {
    const p = f.properties ?? {};
    if (['SIN_OBS_RECIENTE', 'SIN DATOS'].includes(String(p.NIVEL_RIESGO))) { r.sinObs++; continue; }
    const prob = Number(p.PROBABILIDAD_COLAPSO ?? 0);
    if (prob >= 80) r.critico++;
    else if (prob >= 50) r.alto++;
    else if (prob >= 30) r.moderado++;
    else r.bajo++;
  }
  return r;
};

const RANGO_VACIO: RangoFechas = {
  fecha_min: null, fecha_max: null, ultima_observacion: null,
  referencia: { inicio: '2017-01-01', fin: '2019-12-31' }, alertas: [],
};

export default function App() {
  const mapContainer = useRef<HTMLDivElement>(null);
  const map = useRef<mapboxgl.Map | null>(null);
  
  const [fechas, setFechas] = useState<FechaObj[]>([]);
  const [rango, setRango] = useState<RangoFechas>(RANGO_VACIO);
  const [fechaActiva, setFechaActiva] = useState<string>('');
  const [mostrarRegional, setMostrarRegional] = useState(true);
  const [mostrarFisica, setMostrarFisica] = useState(true);
  const [selectedFeature, setSelectedFeature] = useState<Feature | null>(null);
  const [resumen, setResumen] = useState<ResumenDia | null>(null);

  const aplicarFechas = useCallback((data: RangoFechas & { fechas: FechaObj[] }) => {
    setFechas(data.fechas ?? []);
    setRango({
      fecha_min: data.fecha_min, fecha_max: data.fecha_max, ultima_observacion: data.ultima_observacion,
      referencia: data.referencia ?? RANGO_VACIO.referencia, alertas: data.alertas ?? [],
    });
    // Por defecto se muestra el día de la observación más reciente
    const inicial = data.ultima_observacion ?? data.fechas?.[0]?.fecha;
    if (inicial) setFechaActiva(inicial);
    else console.warn("El backend devolvió 0 fechas. Las capas no cargarán.");
  }, []);

  useEffect(() => {
    axios.get(`${API_BASE_URL}/api/fechas`)
      .then(res => aplicarFechas(res.data))
      .catch(err => console.error("Error cargando fechas:", err));
  }, [aplicarFechas]);

  const recargarFechas = async () => {
    try {
      const res = await axios.get(`${API_BASE_URL}/api/fechas/recargar`);
      aplicarFechas(res.data);
    } catch (err) {
      console.error("Error recargando fechas:", err);
    }
  };

  useEffect(() => {
    if (map.current) return;
    
    map.current = new mapboxgl.Map({
      container: mapContainer.current!,
      style: 'mapbox://styles/mapbox/light-v11', 
      center: [-89.5, 19.5],
      zoom: 6.5
    });

    map.current.addControl(new mapboxgl.NavigationControl(), 'top-right');

    map.current.on('load', () => {
      map.current!.resize();
      
      map.current!.addSource('src-regional', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      map.current!.addLayer({
        id: 'layer-regional',
        type: 'fill',
        source: 'src-regional',
        paint: {
          // v2: celdas cuya última observación tiene más de 32 días se pintan en gris
          'fill-color': ['case',
            ['in', ['get', 'NIVEL_RIESGO'], ['literal', ['SIN_OBS_RECIENTE', 'SIN DATOS']]], '#9e9e9e',
            ['step', ['to-number', ['coalesce', ['get', 'PROBABILIDAD_COLAPSO'], 0]], '#86efac', 30, '#fde047', 50, '#f97316', 80, '#ef4444']],
          'fill-opacity': ['case',
            ['in', ['get', 'NIVEL_RIESGO'], ['literal', ['SIN_OBS_RECIENTE', 'SIN DATOS']]], 0.35,
            ['step', ['to-number', ['coalesce', ['get', 'PROBABILIDAD_COLAPSO'], 0]], 0.15, 30, 0.4, 50, 0.6, 80, 0.8]],
          'fill-outline-color': 'rgba(0,0,0,0.1)' 
        }
      });

      map.current!.addSource('src-fisica', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      map.current!.addLayer({
        id: 'layer-fisica',
        type: 'fill',
        source: 'src-fisica',
        paint: { 'fill-color': '#a855f7', 'fill-opacity': 0.15 }
      });
      map.current!.addLayer({
        id: 'layer-fisica-line',
        type: 'line',
        source: 'src-fisica',
        paint: {
          // Polígonos levantados en campo (sitios de control): contorno morado fijo
          'line-color': '#a855f7',
          'line-width': ['interpolate', ['linear'], ['zoom'], 6, 1.5, 12, 3]
        }
      });

      map.current!.on('click', (e) => {
        // Solo las celdas hexagonales tienen serie de tiempo; los polígonos de campo son referencia visual
        const features = map.current!.queryRenderedFeatures(e.point, { layers: ['layer-regional'] });
        if (features.length) {
          setSelectedFeature((features[0] as unknown) as Feature);
        }
      });

      map.current!.on('mouseenter', 'layer-regional', () => map.current!.getCanvas().style.cursor = 'pointer');
      map.current!.on('mouseleave', 'layer-regional', () => map.current!.getCanvas().style.cursor = '');

      // Nombre del sitio al pasar sobre un polígono de campo
      const popup = new mapboxgl.Popup({ closeButton: false, closeOnClick: false });
      map.current!.on('mousemove', 'layer-fisica', (e) => {
        const p = e.features?.[0]?.properties;
        if (!p) return;
        const ha = Number(p.AREA_HA);
        popup.setLngLat(e.lngLat)
          .setHTML(`<b>${String(p.SITIO ?? 'Sitio de control')}</b>${Number.isFinite(ha) ? `<br/>${ha.toFixed(1)} ha` : ''}`)
          .addTo(map.current!);
      });
      map.current!.on('mouseleave', 'layer-fisica', () => popup.remove());
    });
  }, []);

  const fetchData = useCallback(async () => {
    if (!fechaActiva) return;
    try {
      const [resRegional, resControl] = await Promise.all([
        axios.get(`${API_BASE_URL}/api/capas/regional?fecha=${fechaActiva}`),
        axios.get(`${API_BASE_URL}/api/capas/control?fecha=${fechaActiva}`)
      ]);
      setResumen(resumirCeldas(resRegional.data?.features ?? []));

      const updateMapData = () => {
        const srcReg = map.current?.getSource('src-regional') as mapboxgl.GeoJSONSource;
        const srcFis = map.current?.getSource('src-fisica') as mapboxgl.GeoJSONSource;
        if (srcReg) srcReg.setData(resRegional.data);
        if (srcFis) srcFis.setData(resControl.data);
      };

      if (map.current?.isStyleLoaded()) {
        updateMapData();
      } else {
        map.current?.once('styledata', updateMapData);
      }
    } catch (err) {
      console.error("Error sincronizando capas geográficas:", err);
    }
  }, [fechaActiva]);

  useEffect(() => {
    void fetchData();
  }, [fetchData]);

  useEffect(() => {
    if (!map.current?.isStyleLoaded()) return;
    map.current.setLayoutProperty('layer-regional', 'visibility', mostrarRegional ? 'visible' : 'none');
    map.current.setLayoutProperty('layer-fisica', 'visibility', mostrarFisica ? 'visible' : 'none');
    map.current.setLayoutProperty('layer-fisica-line', 'visibility', mostrarFisica ? 'visible' : 'none');
  }, [mostrarRegional, mostrarFisica]);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-900 font-sans">
      <Sidebar 
        fechas={fechas} rango={rango} fechaActiva={fechaActiva} setFechaActiva={setFechaActiva}
        mostrarRegional={mostrarRegional} setMostrarRegional={setMostrarRegional}
        mostrarFisica={mostrarFisica} setMostrarFisica={setMostrarFisica}
        recargarFechas={() => void recargarFechas()}
        resumen={resumen}
      />
      <div className="flex-1 relative h-full">
        <div ref={mapContainer} className="absolute inset-0 h-full w-full" />
      </div>
      
      {selectedFeature && (
        <AnalyticsPanel 
          feature={selectedFeature} 
          fecha={fechaActiva} 
          referencia={rango.referencia}
          onClose={() => setSelectedFeature(null)} 
        />
      )}
    </div>
  );
}