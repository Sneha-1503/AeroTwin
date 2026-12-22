import React, { useEffect, useState } from 'react';
import ThermalSliceViewer from './ThermalSliceViewer.jsx';
import { validateThermalSnapshot } from './validateThermalSnapshot.js';

const MAX_JSON_BYTES = 32 * 1024 * 1024;

/** Standalone loader; pass dataUrl when embedding under a different public path. */
export default function App({ dataUrl = `${import.meta.env.BASE_URL}thermal_slice.json` }) {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState({ status: 'loading', data: null, error: '' });

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setState({ status: 'loading', data: null, error: '' });

    async function load() {
      try {
        let response;
        try {
          response = await fetch(dataUrl, { signal: controller.signal, cache: 'no-store' });
        } catch (error) {
          if (error.name === 'AbortError') throw error;
          throw new Error('The snapshot could not be reached. Check that the local server is running and the JSON file is available.');
        }
        if (!response.ok) {
          if (response.status === 404) throw new Error('The exported thermal_slice.json file was not found.');
          throw new Error(`The snapshot request returned HTTP ${response.status}.`);
        }
        const declaredBytes = Number(response.headers.get('content-length'));
        if (Number.isFinite(declaredBytes) && declaredBytes > MAX_JSON_BYTES) throw new Error('The snapshot exceeds the 32 MB loading limit.');
        const source = await response.text();
        if (source.length > MAX_JSON_BYTES) throw new Error('The snapshot exceeds the 32 MB loading limit.');
        if (response.headers.get('content-type')?.includes('text/html') || /^\s*<(?:!doctype|html)/i.test(source)) {
          throw new Error('The server returned an HTML page instead of thermal_slice.json. The snapshot may be missing from the public folder.');
        }
        let parsed;
        try {
          parsed = JSON.parse(source);
        } catch {
          throw new Error('The snapshot is not valid JSON. Export the snapshot again and copy the complete file.');
        }
        const data = validateThermalSnapshot(parsed);
        if (active) setState({ status: 'ready', data, error: '' });
      } catch (error) {
        if (active && error.name !== 'AbortError') setState({ status: 'error', data: null, error: error.message });
      }
    }

    load();
    return () => {
      active = false;
      controller.abort();
    };
  }, [dataUrl, attempt]);

  const retry = () => setAttempt((current) => current + 1);
  return (
    <main className="thermal-app">
      {state.status === 'ready' ? (
        <ThermalSliceViewer data={state.data} onReload={retry} />
      ) : (
        <section className="thermal-viewer thermal-viewer--status">
          <header className="thermal-viewer__header">
            <div>
              <p className="thermal-viewer__eyebrow">AEROTWIN <span>/</span> DAY 06</p>
              <h1>Thermal field explorer</h1>
              <p className="thermal-viewer__subtitle">Synthetic unit-cube study</p>
            </div>
            <span className="thermal-viewer__snapshot-badge">Static snapshot</span>
          </header>
          <div className="thermal-viewer__status-card" data-testid={`snapshot-${state.status}`} role={state.status === 'error' ? 'alert' : 'status'}>
            <span className="thermal-viewer__status-symbol" aria-hidden="true">{state.status === 'error' ? '↗' : '⋯'}</span>
            <h2>{state.status === 'error' ? 'Snapshot unavailable' : 'Loading exported snapshot…'}</h2>
            <p>{state.status === 'error' ? state.error : 'Reading the saved model’s temperature field and audit metadata.'}</p>
            {state.status === 'error' && (
              <>
                <p className="thermal-viewer__status-help">Run the Day 6 export and copy <code>thermal_slice.json</code> into <code>public</code>, then retry.</p>
                <button type="button" className="thermal-viewer__button thermal-viewer__button--primary" onClick={retry} data-testid="retry-snapshot">Retry snapshot</button>
              </>
            )}
          </div>
        </section>
      )}
    </main>
  );
}
