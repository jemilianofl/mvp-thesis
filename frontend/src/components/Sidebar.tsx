import { useMemo } from 'react';
import type { FechaObj, RangoFechas, ResumenDia } from '../App';

interface SidebarProps {
  readonly fechas: FechaObj[];
  readonly rango: RangoFechas;
  readonly fechaActiva: string;
  readonly setFechaActiva: (f: string) => void;
  readonly mostrarRegional: boolean;
  readonly setMostrarRegional: (v: boolean) => void;
  readonly mostrarFisica: boolean;
  readonly setMostrarFisica: (v: boolean) => void;
  readonly recargarFechas: () => void;
  readonly resumen: ResumenDia | null;
}

const FILAS_RESUMEN: { clave: keyof ResumenDia; etiqueta: string; color: string }[] = [
  { clave: 'critico', etiqueta: 'Crítico (≥80%)', color: '#ef4444' },
  { clave: 'alto', etiqueta: 'Alerta alta (50–80%)', color: '#f97316' },
  { clave: 'moderado', etiqueta: 'Moderado (30–50%)', color: '#fde047' },
  { clave: 'bajo', etiqueta: 'Bajo (<30%)', color: '#86efac' },
  { clave: 'sinObs', etiqueta: 'Sin observación reciente', color: '#9e9e9e' },
];

export default function Sidebar({ 
  fechas, rango, fechaActiva, setFechaActiva, 
  mostrarRegional, setMostrarRegional, 
  mostrarFisica, setMostrarFisica, recargarFechas, resumen
}: SidebarProps) {
  // Años con al menos una observación (más reciente primero)
  const anios = useMemo(() => Array.from(new Set(fechas.map(f => f.fecha.slice(0, 4)))), [fechas]);
  return (
    <div className="w-80 bg-slate-800 p-5 flex flex-col gap-6 shadow-2xl z-10 border-r border-slate-700 overflow-y-auto">
      <div>
        <h1 className="text-xl font-bold text-emerald-400">Degradación del Suelo</h1>
        <p className="text-sm text-slate-200 mt-1">Sistema de alerta temprana · Península de Yucatán</p>
      </div>

      <div className="flex flex-col gap-2">
        <label htmlFor="selector-fecha" className="text-sm font-semibold text-slate-200">Fecha de análisis:</label>
        {/* Cualquier día del histórico: el mapa muestra la última observación de cada celda hasta esa fecha */}
        <input
          id="selector-fecha"
          type="date"
          className="bg-slate-700 border border-slate-600 rounded p-2 text-sm text-white focus:border-emerald-500 outline-none cursor-pointer"
          value={fechaActiva}
          min={rango.fecha_min ?? undefined}
          max={rango.fecha_max ?? undefined}
          onChange={(e) => { if (e.target.value) setFechaActiva(e.target.value); }}
        />
        <p className="text-xs text-slate-400">
          Historial disponible: {rango.fecha_min ?? '—'} a {rango.ultima_observacion ?? '—'}
        </p>

        <label htmlFor="selector-anio" className="text-xs font-semibold text-slate-300 mt-2">Ir a un año:</label>
        <select
          id="selector-anio"
          className="bg-slate-700 border border-slate-600 rounded p-2 text-sm text-white outline-none cursor-pointer"
          value={fechaActiva.slice(0, 4)}
          onChange={(e) => {
            // Última fecha con observación dentro del año elegido
            const f = fechas.find(x => x.fecha.startsWith(e.target.value));
            if (f) setFechaActiva(f.fecha);
          }}
        >
          {anios.map(a => (
            <option key={a} value={a}>{a}{a >= rango.referencia.inicio.slice(0, 4) && a <= rango.referencia.fin.slice(0, 4) ? ' (referencia)' : ''}</option>
          ))}
        </select>

        <label htmlFor="selector-alerta" className="text-xs font-semibold text-slate-300 mt-2">
          Días con alerta ({rango.alertas.length.toLocaleString()}):
        </label>
        <select
          id="selector-alerta"
          className="bg-slate-700 border border-slate-600 rounded p-2 text-sm text-white outline-none cursor-pointer"
          value={rango.alertas.includes(fechaActiva) ? fechaActiva : ''}
          onChange={(e) => { if (e.target.value) setFechaActiva(e.target.value); }}
        >
          <option value="">— elegir —</option>
          {rango.alertas.slice(0, 2000).map(f => (
            <option key={f} value={f}>⚠️ {f}</option>
          ))}
        </select>

        <p className="text-[11px] text-slate-400 mt-1 leading-snug">
          Periodo de referencia (comportamiento normal): {rango.referencia.inicio} a {rango.referencia.fin}.
          Las celdas en gris no tienen imagen despejada en los 32 días previos a la fecha elegida.
        </p>
        <button 
          onClick={recargarFechas}
          className="mt-2 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold py-2 px-4 rounded transition-colors"
        >
          ↻ Actualizar Datos Satelitales
        </button>
      </div>

      {resumen && resumen.total > 0 && (
        <div className="bg-slate-900/60 p-4 rounded-lg border border-slate-700">
          <p className="text-sm font-semibold text-slate-200">Resumen del {fechaActiva}</p>
          <p className="text-[11px] text-slate-400 mb-3">{resumen.total.toLocaleString()} celdas de la península</p>
          {FILAS_RESUMEN.map(({ clave, etiqueta, color }) => {
            const n = resumen[clave];
            const pct = (100 * n) / resumen.total;
            return (
              <div key={clave} className="mb-2">
                <div className="flex justify-between text-xs text-slate-200">
                  <span className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: color }} />{etiqueta}</span>
                  <span className="tabular-nums">{n.toLocaleString()} <span className="text-slate-400">({pct.toFixed(1)}%)</span></span>
                </div>
                <div className="h-1.5 bg-slate-700 rounded mt-1"><div className="h-1.5 rounded" style={{ width: `${pct}%`, background: color }} /></div>
              </div>
            );
          })}
          <p className="text-[11px] text-slate-400 mt-2">Haz clic en una celda del mapa para ver su historial.</p>
        </div>
      )}

      <div className="flex flex-col gap-3 border-t border-slate-700 pt-4">
        <label className="flex items-center gap-3 cursor-pointer">
          <input type="checkbox" checked={mostrarRegional} onChange={(e) => setMostrarRegional(e.target.checked)} className="accent-emerald-500 w-4 h-4"/>
          <span className="text-sm font-medium text-slate-200">Mapa de riesgo regional (celdas)</span>
        </label>
        <label className="flex items-center gap-3 cursor-pointer">
          <input type="checkbox" checked={mostrarFisica} onChange={(e) => setMostrarFisica(e.target.checked)} className="accent-emerald-500 w-4 h-4"/>
          <span className="text-sm font-medium text-slate-200">Polígonos de verificación en campo</span>
        </label>
      </div>

      <div className="bg-slate-900/80 p-4 rounded-lg border border-slate-700 mt-auto">
        <p className="text-sm font-semibold text-slate-200 mb-3">Probabilidad de degradación</p>
        {FILAS_RESUMEN.map(({ clave, etiqueta, color }) => (
          <div key={clave} className="flex items-center gap-2 mb-2"><div className="w-3 h-3" style={{ background: color }}></div><span className="text-sm text-slate-200">{etiqueta}</span></div>
        ))}
        <p className="text-sm font-semibold text-slate-200 mb-2 border-t border-slate-700 pt-3 mt-2">Referencia de campo</p>
        <div className="flex items-center gap-2"><div className="w-3 h-3 border-[2px] border-[#a855f7] bg-[#a855f7]/20"></div><span className="text-sm text-slate-200">Polígonos de verificación en campo</span></div>
      </div>
    </div>
  );
}