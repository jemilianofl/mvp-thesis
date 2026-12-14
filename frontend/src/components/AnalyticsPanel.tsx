import { useEffect, useState, useMemo } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
         ComposedChart, Scatter, ReferenceArea, ReferenceLine } from 'recharts';
import axios from 'axios';
import type { Feature } from 'geojson';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

// Nombre legible y unidades de cada variable que devuelve /api/serie_tiempo
const ETIQUETAS: Record<string, { nombre: string; unidad?: string; nd?: number }> = {
  NDVI: { nombre: 'NDVI (verdor)' },
  BSI: { nombre: 'Índice de suelo desnudo (BSI)' },
  GCI: { nombre: 'Clorofila (GCI)' },
  ANOM_NDVI: { nombre: 'Anomalía de NDVI vs. línea base' },
  ANOM_BSI: { nombre: 'Anomalía de BSI vs. línea base' },
  RADAR_VV: { nombre: 'Radar VV', unidad: 'dB', nd: 2 },
  RADAR_VH: { nombre: 'Radar VH', unidad: 'dB', nd: 2 },
  PRECIP_DIA: { nombre: 'Lluvia del día', unidad: 'mm', nd: 1 },
  PRECIP_30D: { nombre: 'Lluvia acumulada 30 días', unidad: 'mm', nd: 0 },
  PRECIP_90D: { nombre: 'Lluvia acumulada 90 días', unidad: 'mm', nd: 0 },
  TMAX_DIA: { nombre: 'Temp. máxima del día', unidad: '°C', nd: 1 },
  TMAX_30D: { nombre: 'Temp. máxima media 30 días', unidad: '°C', nd: 1 },
  ESTRES_30D: { nombre: 'Estrés hídrico 30 días', nd: 2 },
  DT_DIAS: { nombre: 'Días desde la imagen anterior', unidad: 'días', nd: 0 },
  EDAD_OBS_DIAS: { nombre: 'Antigüedad de la última imagen', unidad: 'días', nd: 0 },
};
const etiqueta = (k: string) => ETIQUETAS[k]?.nombre ?? k.replaceAll('_', ' ');
const conUnidad = (k: string) => (ETIQUETAS[k]?.unidad ? `${etiqueta(k)} (${ETIQUETAS[k].unidad})` : etiqueta(k));
const NO_GRAFICABLES = ['fecha', 'Riesgo_IA', 'PROBABILIDAD_COLAPSO', 'ENSAMBLE_PRED', 'ID_POLIGONO', 'NIVEL_RIESGO', 'FECHA_ULTIMA_OBS'];
const VENTANAS = [7, 30, 90];
const ESTILO_TOOLTIP = { backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: '#fff' };

interface AnalyticsPanelProps {
  readonly feature: Feature | null;
  readonly fecha: string;
  readonly referencia: { inicio: string; fin: string };
  readonly onClose: () => void;
}

interface ObsHistorial {
  fecha: string;
  t: number;
  NDVI: number | null;
  NDVI_ESPERADO: number | null;
  ANOM_NDVI: number | null;
  PROBABILIDAD_COLAPSO: number | null;
  CONSENSO: number | null;
}

interface AnioHistorial {
  anio: number;
  ndvi_mediana: number | null;
  anom_ndvi_mediana: number | null;
  pct_anomalas: number | null;
  n_obs: number | null;
}

const aTiempo = (f: string) => new Date(`${f}T00:00:00Z`).getTime();
const fmtFecha = (t: number) => new Date(t).toISOString().slice(0, 10);

export default function AnalyticsPanel({ feature, fecha, referencia, onClose }: AnalyticsPanelProps) {
  const [timeSeries, setTimeSeries] = useState<Record<string, number | string | null>[]>([]);
  const [historial, setHistorial] = useState<ObsHistorial[]>([]);
  const [anual, setAnual] = useState<AnioHistorial[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [variable, setVariable] = useState('NDVI');
  const [dias, setDias] = useState(30);

  useEffect(() => {
    const idPoligono = feature?.properties?.ID_POLIGONO as string | undefined;
    if (!idPoligono) {
      return;
    }
    
    setLoading(true);
    setError(null);
    axios.get(`${API_BASE_URL}/api/serie_tiempo/${idPoligono}?fecha=${fecha}&dias=${dias}`)
      .then(res => setTimeSeries(res.data))
      .catch(err => {
        console.error("Error cargando serie temporal:", err);
        setError("Fallo al consultar historial de la celda.");
      })
      .finally(() => setLoading(false));
  }, [feature, fecha, dias]);

  // Historial completo de la celda (no depende de la fecha elegida): línea base vs. observado
  useEffect(() => {
    const idPoligono = feature?.properties?.ID_POLIGONO as string | undefined;
    if (!idPoligono) return;
    axios.get(`${API_BASE_URL}/api/historial/${idPoligono}`)
      .then(res => {
        const obs = (res.data.observaciones ?? []) as Omit<ObsHistorial, 't'>[];
        setHistorial(obs.map(o => ({ ...o, t: aTiempo(o.fecha) })));
        setAnual(res.data.anual ?? []);
      })
      .catch(() => { setHistorial([]); setAnual([]); });
  }, [feature]);

  const anomalas = useMemo(() => historial.filter(o => o.CONSENSO === 1), [historial]);

  // Solo se ofrecen las variables que tienen al menos un valor en la ventana
  const dynamicKeys = useMemo(() => {
    if (timeSeries.length === 0) return [];
    return Object.keys(timeSeries[0]).filter(key =>
      !NO_GRAFICABLES.includes(key) && timeSeries.some(r => r[key] !== null && r[key] !== undefined)
    );
  }, [timeSeries]);
  const variableActiva = dynamicKeys.includes(variable) ? variable : (dynamicKeys[0] ?? variable);

  if (!feature?.properties) {
      return (
          <div className="w-[450px] bg-slate-800 p-5 shadow-2xl border-l border-slate-700 z-10 flex flex-col justify-center items-center flex-shrink-0">
             <p className="text-slate-500 text-sm">Seleccione una celda en el mapa para ver su evolución.</p>
          </div>
      );
  }
  
  const props = feature.properties as Record<string, string | number>;
  const lastDataPoint = timeSeries.length > 0 ? timeSeries.at(-1) || {} : {};

  const riesgoNum = props.PROBABILIDAD_COLAPSO == null ? null : Number(props.PROBABILIDAD_COLAPSO);
  
  let diagText = 'ESTABLE';
  if (props.NIVEL_RIESGO && String(props.NIVEL_RIESGO).toUpperCase() !== 'NAN') {
      diagText = String(props.NIVEL_RIESGO);
  } else if (riesgoNum !== null && riesgoNum > 0) {
      diagText = 'CALCULADO';
  }
  const nivelRiesgoSeguro = diagText.toUpperCase();
  
  const hexId = String(props.ID_POLIGONO || 'N/A');
  const esAnomaliaFisica = Number(props.ENSAMBLE_PRED) === 1;

  return (
    <div className="w-[450px] bg-slate-800 p-5 shadow-2xl border-l border-slate-700 z-10 flex flex-col overflow-y-auto flex-shrink-0 relative">
      
      <button 
        onClick={onClose} 
        className="absolute top-4 right-4 text-slate-400 hover:text-white font-bold text-lg cursor-pointer"
        title="Cerrar panel"
      >
        ✕
      </button>

      <h2 className="text-lg font-bold text-white mb-1 pr-6">Evolución de la celda</h2>
      <p className="text-sm text-slate-400 mb-4">Identificador: {hexId}</p>

      <div className="mb-4 bg-slate-900 p-3 rounded border border-slate-700 flex justify-between items-center shadow-inner">
        <div>
          <p className="text-xs text-slate-400">Probabilidad de degradación (IA)</p>
          <p className={`text-2xl font-bold ${(riesgoNum ?? 0) > 50 ? 'text-red-400' : 'text-emerald-400'}`}>
            {riesgoNum === null ? 'Sin dato' : `${riesgoNum.toFixed(1)}%`}
          </p>
          {props.FECHA_ULTIMA_OBS && (
            <p className="text-[10px] text-slate-500">Última imagen: {String(props.FECHA_ULTIMA_OBS)}</p>
          )}
        </div>
        <div className="text-right">
            <p className="text-xs text-slate-400">Diagnóstico Preventivo</p>
            <p className="text-sm font-bold uppercase mt-1 text-slate-200">{nivelRiesgoSeguro}</p>
        </div>
      </div>
      
      {esAnomaliaFisica && (
          <div className="mb-4 bg-red-900/30 border border-red-500/50 p-2 rounded text-center">
              <span className="text-xs text-red-400 font-bold uppercase tracking-wider">⚠️ Degradación del suelo detectada</span>
          </div>
      )}

      <h3 className="text-sm font-semibold text-slate-200 mt-2 mb-1">Línea base e historial completo (NDVI)</h3>
      <p className="text-[11px] text-slate-400 mb-2 leading-snug">
        Puntos: NDVI observado en cada imagen despejada. Línea: NDVI esperado según la estación del año y la
        lluvia, ajustado con el periodo de referencia (franja verde). Rojo: observaciones anómalas (consenso IF + LOF).
        La línea punteada marca la fecha elegida.
      </p>
      <div className="h-[260px] min-h-[260px] w-full shrink-0">
        {historial.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={historial} margin={{ top: 10, right: 10, left: -20, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="t" type="number" scale="time" domain={['dataMin', 'dataMax']} stroke="#94a3b8" fontSize={10}
                     tickFormatter={(t: number) => fmtFecha(t).slice(0, 4)} minTickGap={25} />
              <YAxis stroke="#94a3b8" fontSize={10} domain={[-0.2, 1]} />
              <Tooltip labelFormatter={(t) => fmtFecha(Number(t))} contentStyle={ESTILO_TOOLTIP} itemStyle={{ fontSize: '12px' }} />
              <Legend wrapperStyle={{ fontSize: '11px' }} />
              <ReferenceArea x1={aTiempo(referencia.inicio)} x2={aTiempo(referencia.fin)} fill="#10b981" fillOpacity={0.12} />
              {fecha && <ReferenceLine x={aTiempo(fecha)} stroke="#fbbf24" strokeDasharray="4 4" />}
              <Scatter dataKey="NDVI" name="NDVI observado" fill="#38bdf8" shape="circle" r={1.5} isAnimationActive={false} />
              <Line dataKey="NDVI_ESPERADO" name="NDVI esperado (línea base)" stroke="#10b981" dot={false} strokeWidth={1.5} isAnimationActive={false} connectNulls />
              <Scatter data={anomalas} dataKey="NDVI" name="Anómala" fill="#ef4444" r={2.5} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <p className="text-xs text-slate-500 italic text-center py-10">Sin historial para esta celda (¿ya corriste el modo <code>local</code> y reiniciaste el backend?).</p>
        )}
      </div>

      {anual.length > 0 && (
        <div className="mt-3 max-h-48 overflow-y-auto border border-slate-700 rounded shrink-0">
          <table className="w-full text-[11px] text-slate-300">
            <thead className="bg-slate-900 sticky top-0">
              <tr><th className="p-1 text-left">Año</th><th className="p-1">NDVI mediano</th><th className="p-1">Anomalía</th><th className="p-1">% anómalas</th><th className="p-1">Imágenes</th></tr>
            </thead>
            <tbody>
              {anual.map(a => {
                const enRef = String(a.anio) >= referencia.inicio.slice(0, 4) && String(a.anio) <= referencia.fin.slice(0, 4);
                return (
                  <tr key={a.anio} className={enRef ? 'bg-emerald-900/30' : ''}>
                    <td className="p-1">{a.anio}{enRef ? ' (ref.)' : ''}</td>
                    <td className="p-1 text-center">{a.ndvi_mediana?.toFixed(3) ?? '—'}</td>
                    <td className={`p-1 text-center ${(a.anom_ndvi_mediana ?? 0) < -0.05 ? 'text-red-400' : ''}`}>{a.anom_ndvi_mediana?.toFixed(3) ?? '—'}</td>
                    <td className="p-1 text-center">{a.pct_anomalas?.toFixed(1) ?? '—'}</td>
                    <td className="p-1 text-center">{a.n_obs ?? '—'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <div className="flex items-center justify-between mt-6 mb-2 gap-2">
        <h3 className="text-sm font-semibold text-slate-200">Últimos días hasta la fecha elegida</h3>
        <div className="flex gap-1">
          {VENTANAS.map(v => (
            <button key={v} onClick={() => setDias(v)}
              className={`text-[11px] px-2 py-0.5 rounded border ${dias === v ? 'bg-emerald-600 border-emerald-500 text-white' : 'border-slate-600 text-slate-300 hover:bg-slate-700'}`}>
              {v} d
            </button>
          ))}
        </div>
      </div>
      <label htmlFor="selector-variable" className="text-[11px] text-slate-400 mb-1">Variable a comparar con el riesgo:</label>
      <select id="selector-variable" value={variableActiva} onChange={(e) => setVariable(e.target.value)}
        className="bg-slate-700 border border-slate-600 rounded p-1.5 text-xs text-white outline-none cursor-pointer mb-2">
        {dynamicKeys.map(k => <option key={k} value={k}>{conUnidad(k)}</option>)}
      </select>
      <div className="h-[240px] min-h-[240px] w-full shrink-0">
        {loading ? (
          <div className="h-full flex items-center justify-center">
            <p className="text-slate-500 text-sm animate-pulse">Consultando lecturas satelitales...</p>
          </div>
        ) : error ? (
          <div className="h-full flex items-center justify-center">
            <p className="text-red-400 text-sm">{error}</p>
          </div>
        ) : timeSeries.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={timeSeries} margin={{ top: 10, right: 0, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="fecha" stroke="#94a3b8" fontSize={10} tickMargin={5} minTickGap={30} tickFormatter={(f: string) => f.slice(5)} />
              <YAxis yAxisId="left" stroke="#38bdf8" fontSize={10} domain={['auto', 'auto']} />
              <YAxis yAxisId="right" orientation="right" stroke="#fbbf24" fontSize={10} domain={[0, 100]} />
              <Tooltip contentStyle={ESTILO_TOOLTIP} itemStyle={{ fontSize: '12px' }}
                labelStyle={{ fontSize: '12px', color: '#94a3b8', marginBottom: '4px' }} />
              <Legend wrapperStyle={{ fontSize: '11px' }} />
              <Line yAxisId="left" type="monotone" dataKey={variableActiva} stroke="#38bdf8" strokeWidth={2}
                dot={dias <= 30 ? { r: 2 } : false} connectNulls name={conUnidad(variableActiva)} />
              <Line yAxisId="right" type="stepAfter" dataKey="Riesgo_IA" stroke="#fbbf24" strokeWidth={2}
                strokeDasharray="4 4" dot={false} name="Probabilidad de degradación (%)" />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <p className="text-xs text-slate-500 italic text-center py-10">Sin registro para trazar evolución.</p>
        )}
      </div>
      <p className="text-[10px] text-slate-500 mt-1">Entre imágenes despejadas el valor se mantiene igual al de la última imagen; si pasan más de 32 días el riesgo queda vacío.</p>

      <h3 className="text-sm font-semibold text-slate-200 mt-6 mb-2">Variables en la fecha elegida</h3>
      <div className="grid grid-cols-2 gap-2">
        {Object.entries(lastDataPoint)
          .filter(([key, value]) => !NO_GRAFICABLES.includes(key) && value !== null && value !== undefined)
          .map(([key, value]) => {
            const valNum = Number(value);
            const nd = ETIQUETAS[key]?.nd ?? 3;
            const displayValue = Number.isNaN(valNum) ? String(value) : valNum.toFixed(nd);
            return (
              <div key={key} className="bg-slate-900 p-2 rounded border border-slate-700 flex flex-col">
                <p className="text-[10px] text-slate-400 leading-tight" title={key}>{etiqueta(key)}</p>
                <p className="text-sm font-semibold text-slate-200 mt-1 tabular-nums">
                  {displayValue}{ETIQUETAS[key]?.unidad ? <span className="text-[10px] text-slate-400"> {ETIQUETAS[key].unidad}</span> : null}
                </p>
              </div>
            );
          })}
      </div>
    </div>
  );
}