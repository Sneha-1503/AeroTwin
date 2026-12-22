import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { fieldColorLinear, linearRgbToBytes, linearRgbToCss, OVER_COLOR, UNDER_COLOR } from './thermalColors.js';
import { validateThermalSnapshot } from './validateThermalSnapshot.js';
import './ThermalSliceViewer.css';

const MODES = [
  { id: 'prediction', label: 'Prediction', field: 'predicted_temperature_c' },
  { id: 'reference', label: 'Reference', field: 'reference_temperature_c' },
  { id: 'error', label: 'Absolute error', field: 'absolute_error_c' },
];

function metric(value) {
  if (value === 0) return '0.000';
  return Math.abs(value) < 0.001 || Math.abs(value) >= 100000 ? value.toExponential(3) : value.toFixed(3);
}

function tick(value) {
  if (value === 0) return '0';
  return Math.abs(value) < 0.01 || Math.abs(value) >= 10000 ? value.toExponential(1) : Number(value.toPrecision(3)).toString();
}

function nearestIndex(axis, value) {
  let low = 0;
  let high = axis.length - 1;
  while (high - low > 1) {
    const middle = Math.floor((low + high) / 2);
    if (axis[middle] < value) low = middle;
    else high = middle;
  }
  return Math.abs(axis[low] - value) < Math.abs(axis[high] - value) ? low : high;
}

function fillColors(geometry, data, mode) {
  const values = data.fields[MODES.find((entry) => entry.id === mode).field];
  const colors = geometry.getAttribute('color');
  for (let index = 0; index < values.length; index += 1) {
    const color = fieldColorLinear(values[index], mode, data.color_ranges.absolute_error_c);
    colors.setXYZ(index, color[0], color[1], color[2]);
  }
  colors.needsUpdate = true;
}

function makeSliceGeometry(data) {
  const { nx, ny, x, y, value: z } = data.slice;
  const positions = new Float32Array(nx * ny * 3);
  const indices = new Uint32Array((nx - 1) * (ny - 1) * 6);
  for (let iy = 0; iy < ny; iy += 1) {
    for (let ix = 0; ix < nx; ix += 1) {
      const index = iy * nx + ix;
      positions.set([x[ix], y[iy], z], index * 3);
      if (ix < nx - 1 && iy < ny - 1) {
        const offset = (iy * (nx - 1) + ix) * 6;
        indices.set([index, index + 1, index + nx + 1, index, index + nx + 1, index + nx], offset);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(nx * ny * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeBoundingSphere();
  return geometry;
}

function axisLabel(text, position) {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const context = canvas.getContext('2d');
  context.font = '600 68px system-ui, sans-serif';
  context.fillStyle = '#3c5571';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(text, 64, 64);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, toneMapped: false }));
  sprite.position.set(...position);
  sprite.scale.set(0.11, 0.11, 1);
  return sprite;
}

function disposeScene(scene) {
  scene.traverse((object) => {
    object.geometry?.dispose();
    const materials = Array.isArray(object.material) ? object.material : object.material ? [object.material] : [];
    materials.forEach((material) => {
      material.map?.dispose();
      material.dispose();
    });
  });
}

function ThermalScene({ data, mode, selected, onSelect, sceneApi }) {
  const host = useRef(null);
  const runtime = useRef(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const container = host.current;
    const scene = new THREE.Scene();
    let renderer;
    let controls;
    let observer;
    let frame = 0;
    let lost = false;
    let pointerStart = null;
    let onPointerDown;
    let onPointerUp;
    let onContextLost;
    setError('');

    function cleanup() {
      cancelAnimationFrame(frame);
      observer?.disconnect();
      controls?.dispose();
      if (renderer) {
        renderer.domElement.removeEventListener('pointerdown', onPointerDown);
        renderer.domElement.removeEventListener('pointerup', onPointerUp);
        renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      }
      disposeScene(scene);
      renderer?.dispose();
      renderer?.domElement.remove();
      runtime.current = null;
      sceneApi.current = null;
    }

    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.setClearColor('#f4f7fb', 1);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.domElement.setAttribute('aria-label', 'Rotatable unit cube with the exported XY thermal slice. Use the sample selectors for keyboard access to every value.');
      renderer.domElement.setAttribute('role', 'img');
      renderer.domElement.dataset.testid = 'three-canvas';
      container.appendChild(renderer.domElement);

      const camera = new THREE.PerspectiveCamera(39, 1, 0.01, 100);
      camera.up.set(0, 0, 1);
      camera.position.set(1.8, -1.8, 1.75);
      controls = new OrbitControls(camera, renderer.domElement);
      controls.target.set(0.5, 0.5, 0.5);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.enablePan = false;
      controls.minDistance = 0.8;
      controls.maxDistance = 6;
      controls.update();
      controls.saveState();

      const geometry = makeSliceGeometry(data);
      fillColors(geometry, data, mode);
      const plane = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        toneMapped: false,
      }));
      scene.add(plane);

      const box = new THREE.BoxGeometry(1, 1, 1);
      const outline = new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color: '#7f92a7', transparent: true, opacity: 0.7, toneMapped: false }));
      box.dispose();
      outline.position.set(0.5, 0.5, 0.5);
      scene.add(outline);

      const borderGeometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, data.slice.value),
        new THREE.Vector3(1, 0, data.slice.value),
        new THREE.Vector3(1, 1, data.slice.value),
        new THREE.Vector3(0, 1, data.slice.value),
      ]);
      scene.add(new THREE.LineLoop(borderGeometry, new THREE.LineBasicMaterial({ color: '#4f667c', transparent: true, opacity: 0.7, depthTest: false, toneMapped: false })));
      scene.add(axisLabel('x', [1.1, 0, 0]), axisLabel('y', [0, 1.1, 0]), axisLabel('z', [0, 0, 1.1]));

      const marker = new THREE.Group();
      const outer = new THREE.Mesh(new THREE.RingGeometry(0.015, 0.023, 32), new THREE.MeshBasicMaterial({ color: '#17334d', side: THREE.DoubleSide, depthTest: false, toneMapped: false }));
      const inner = new THREE.Mesh(new THREE.RingGeometry(0.009, 0.016, 32), new THREE.MeshBasicMaterial({ color: '#ffffff', side: THREE.DoubleSide, depthTest: false, toneMapped: false }));
      outer.renderOrder = 10;
      inner.renderOrder = 11;
      marker.add(outer, inner);
      marker.position.set(data.slice.x[selected.ix], data.slice.y[selected.iy], data.slice.value + 0.001);
      scene.add(marker);

      const raycaster = new THREE.Raycaster();
      const pointer = new THREE.Vector2();
      onPointerDown = (event) => {
        pointerStart = event.button === 0 ? { x: event.clientX, y: event.clientY } : null;
      };
      onPointerUp = (event) => {
        if (!pointerStart || Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 5) {
          pointerStart = null;
          return;
        }
        pointerStart = null;
        const bounds = renderer.domElement.getBoundingClientRect();
        pointer.set(2 * (event.clientX - bounds.left) / bounds.width - 1, 1 - 2 * (event.clientY - bounds.top) / bounds.height);
        raycaster.setFromCamera(pointer, camera);
        const hit = raycaster.intersectObject(plane)[0];
        if (hit) onSelect(nearestIndex(data.slice.x, hit.point.x), nearestIndex(data.slice.y, hit.point.y));
      };
      onContextLost = (event) => {
        event.preventDefault();
        lost = true;
        setError('The browser lost its WebGL context. Reload the snapshot to restore the 3D view.');
      };
      renderer.domElement.addEventListener('pointerdown', onPointerDown);
      renderer.domElement.addEventListener('pointerup', onPointerUp);
      renderer.domElement.addEventListener('webglcontextlost', onContextLost);

      const resize = () => {
        const width = Math.max(1, container.clientWidth);
        const height = Math.max(1, container.clientHeight);
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      };
      observer = new ResizeObserver(resize);
      observer.observe(container);
      resize();
      runtime.current = { geometry, marker };
      sceneApi.current = { reset: () => controls.reset() };
      const render = () => {
        frame = requestAnimationFrame(render);
        if (!lost) {
          controls.update();
          renderer.render(scene, camera);
        }
      };
      render();
    } catch {
      cleanup();
      setError('Your browser could not start WebGL. Try a browser with hardware acceleration enabled. The exported sample values remain available below.');
    }
    return cleanup;
    // Mode and selection update existing buffers in the effects below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, onSelect, sceneApi]);

  useEffect(() => {
    if (runtime.current) fillColors(runtime.current.geometry, data, mode);
  }, [data, mode]);

  useEffect(() => {
    if (runtime.current) runtime.current.marker.position.set(data.slice.x[selected.ix], data.slice.y[selected.iy], data.slice.value + 0.001);
  }, [data, selected]);

  return (
    <div className="thermal-viewer__canvas" ref={host}>
      {error ? (
        <div className="thermal-viewer__webgl-error" role="alert" data-testid="webgl-error"><strong>3D view unavailable</strong><p>{error}</p></div>
      ) : (
        <div className="thermal-viewer__canvas-hint" aria-hidden="true"><span>Drag to orbit</span><span>Scroll to zoom</span><span>Click slice to inspect</span></div>
      )}
    </div>
  );
}

function ColorLegend({ data, mode }) {
  const canvas = useRef(null);
  const isError = mode === 'error';
  const range = isError ? data.color_ranges.absolute_error_c : data.color_ranges.temperature_c;

  useEffect(() => {
    const context = canvas.current.getContext('2d');
    const width = canvas.current.width;
    const height = canvas.current.height;
    const pixels = context.createImageData(width, height);
    for (let x = 0; x < width; x += 1) {
      const value = range[0] + x / (width - 1) * (range[1] - range[0]);
      const bytes = linearRgbToBytes(fieldColorLinear(value, mode, data.color_ranges.absolute_error_c));
      for (let y = 0; y < height; y += 1) {
        const index = (y * width + x) * 4;
        pixels.data.set([...bytes, 255], index);
      }
    }
    context.putImageData(pixels, 0, 0);
  }, [data, mode, range]);

  return (
    <div className="thermal-viewer__legend" data-testid="thermal-legend">
      <div className="thermal-viewer__legend-heading"><strong>{isError ? 'Absolute error (°C)' : 'Temperature (°C)'}</strong><span>{isError ? 'This slice’s error range' : 'Fixed scale for prediction and reference'}</span></div>
      <canvas ref={canvas} width="512" height="18" aria-label={`${isError ? 'Error' : 'Temperature'} color scale, ${range[0]} to ${range[1]} degrees Celsius`} />
      <div className="thermal-viewer__legend-ticks">{[0, 0.25, 0.5, 0.75, 1].map((fraction) => <span key={fraction}>{tick(range[0] + fraction * (range[1] - range[0]))}</span>)}</div>
      {!isError && (
        <div className="thermal-viewer__overflow-legend">
          <span><i style={{ background: linearRgbToCss(UNDER_COLOR) }} aria-hidden="true" />Below 300 °C <b data-testid="under-range-count">{data.summary.below_temperature_range_count.toLocaleString('en-US')}</b></span>
          <span><i style={{ background: linearRgbToCss(OVER_COLOR) }} aria-hidden="true" />Above 400 °C <b data-testid="over-range-count">{data.summary.above_temperature_range_count.toLocaleString('en-US')}</b></span>
          <small>Prediction samples · values retained</small>
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value, unit, detail, testId }) {
  return <div className="thermal-viewer__metric"><p>{label}</p><div><strong data-testid={testId}>{value}</strong>{unit && <span>{unit}</span>}</div><small>{detail}</small></div>;
}

function ValidThermalSliceViewer({ data, onReload }) {
  const [mode, setMode] = useState('prediction');
  const [selected, setSelected] = useState(() => ({ ix: Math.floor(data.slice.nx / 2), iy: Math.floor(data.slice.ny / 2) }));
  const sceneApi = useRef(null);
  const onSelect = useCallback((ix, iy) => setSelected({ ix, iy }), []);
  const safeSelected = {
    ix: Math.min(data.slice.nx - 1, selected.ix),
    iy: Math.min(data.slice.ny - 1, selected.iy),
  };
  const index = safeSelected.iy * data.slice.nx + safeSelected.ix;
  const currentMode = MODES.find((entry) => entry.id === mode);
  useEffect(() => setSelected({ ix: Math.floor(data.slice.nx / 2), iy: Math.floor(data.slice.ny / 2) }), [data]);

  const chooseIndex = (axis, value) => {
    const limit = axis === 'ix' ? data.slice.nx : data.slice.ny;
    const parsed = Number(value);
    if (Number.isFinite(parsed)) setSelected((current) => ({ ...current, [axis]: Math.min(limit - 1, Math.max(0, Math.round(parsed))) }));
  };

  return (
    <section className="thermal-viewer" data-testid="thermal-viewer">
      <header className="thermal-viewer__header">
        <div>
          <p className="thermal-viewer__eyebrow">AEROTWIN <span>/</span> DAY 06</p>
          <h1>Thermal field explorer</h1>
          <p className="thermal-viewer__subtitle">Synthetic unit-cube study</p>
        </div>
        <div className="thermal-viewer__header-actions">
          <span className="thermal-viewer__snapshot-badge"><i aria-hidden="true" />Static snapshot</span>
          {onReload && <button type="button" className="thermal-viewer__button" onClick={onReload}>Reload snapshot</button>}
        </div>
      </header>

      <div className="thermal-viewer__audit"><span><i aria-hidden="true">✓</i>Numerical audit completed</span><p>No engineering acceptance threshold supplied.</p></div>
      <div className="thermal-viewer__metrics">
        <MetricCard label="Day 5 test RMSE" value={metric(data.audit.test_rmse_c)} unit="°C" detail="Original held-out test set" testId="audit-test-rmse" />
        <MetricCard label="Uniform PDE RMS" value={metric(data.audit.uniform_pde_rms)} detail="Normalized residual units · Day 5 audit" testId="audit-pde-rms" />
        <MetricCard label="Selected checkpoint" value={data.model.best_validation_step.toLocaleString('en-US')} unit="step" detail="Best validation checkpoint" testId="checkpoint-step" />
      </div>

      <div className="thermal-viewer__workspace">
        <section className="thermal-viewer__field-card" aria-labelledby="thermal-field-heading">
          <div className="thermal-viewer__field-top">
            <div><h2 id="thermal-field-heading">XY {mode === 'error' ? 'error' : 'temperature'} slice</h2><p>Geometry: unit cube <span>·</span> {data.slice.nx} × {data.slice.ny} samples</p></div>
            <button type="button" className="thermal-viewer__button thermal-viewer__button--small" onClick={() => sceneApi.current?.reset()} data-testid="reset-view">Reset view</button>
          </div>
          <div className="thermal-viewer__toolbar">
            <div className="thermal-viewer__modes" role="group" aria-label="Field display">
              {MODES.map((entry) => <button type="button" key={entry.id} aria-pressed={mode === entry.id} onClick={() => setMode(entry.id)} data-testid={`mode-${entry.id}`}>{entry.label}</button>)}
            </div>
            <div className="thermal-viewer__slice-chips"><span>t = {data.slice.time.toFixed(3)}</span><span>z = {data.slice.value.toFixed(3)}</span></div>
          </div>
          <ThermalScene data={data} mode={mode} selected={safeSelected} onSelect={onSelect} sceneApi={sceneApi} />
          <ColorLegend data={data} mode={mode} />
        </section>

        <aside className="thermal-viewer__sidebar">
          <section className="thermal-viewer__sample" aria-labelledby="thermal-sample-heading">
            <div className="thermal-viewer__section-kicker">POINT INSPECTOR</div>
            <h2 id="thermal-sample-heading">Nearest exported sample</h2>
            <p className="thermal-viewer__sample-help">Click the slice or choose grid indices.</p>
            <div className="thermal-viewer__index-inputs">
              <label>x index<input type="number" min="0" max={data.slice.nx - 1} step="1" value={safeSelected.ix} onChange={(event) => chooseIndex('ix', event.target.value)} data-testid="sample-ix" /></label>
              <label>y index<input type="number" min="0" max={data.slice.ny - 1} step="1" value={safeSelected.iy} onChange={(event) => chooseIndex('iy', event.target.value)} data-testid="sample-iy" /></label>
            </div>
            <dl className="thermal-viewer__coordinates">
              <div><dt>x</dt><dd data-testid="sample-x">{data.slice.x[safeSelected.ix].toFixed(5)}</dd></div>
              <div><dt>y</dt><dd data-testid="sample-y">{data.slice.y[safeSelected.iy].toFixed(5)}</dd></div>
              <div><dt>z</dt><dd>{data.slice.value.toFixed(5)}</dd></div>
              <div><dt>t</dt><dd>{data.slice.time.toFixed(5)}</dd></div>
            </dl>
            <p className="thermal-viewer__units">Normalized simulation units: space 0–1, time 0–10. Time is displayed as exported.</p>
            <dl className="thermal-viewer__sample-values" aria-live="polite" aria-atomic="true">
              <div className={mode === 'prediction' ? 'thermal-viewer__sample-value--active' : ''}><dt>Predicted</dt><dd><strong data-testid="selected-predicted" title={`${data.fields.predicted_temperature_c[index]} °C`}>{metric(data.fields.predicted_temperature_c[index])}</strong> <span>°C</span></dd></div>
              <div className={mode === 'reference' ? 'thermal-viewer__sample-value--active' : ''}><dt>Reference</dt><dd><strong data-testid="selected-reference" title={`${data.fields.reference_temperature_c[index]} °C`}>{metric(data.fields.reference_temperature_c[index])}</strong> <span>°C</span></dd></div>
              <div className={mode === 'error' ? 'thermal-viewer__sample-value--active' : ''}><dt>Absolute error</dt><dd><strong data-testid="selected-error" title={`${data.fields.absolute_error_c[index]} °C`}>{metric(data.fields.absolute_error_c[index])}</strong> <span>°C</span></dd></div>
            </dl>
            <p className="thermal-viewer__sample-note">Readout uses a stored grid sample. Colors interpolate between mesh vertices.</p>
          </section>
          <section className="thermal-viewer__slice-summary" aria-labelledby="thermal-summary-heading">
            <h2 id="thermal-summary-heading">Current slice</h2>
            <dl>
              <div><dt>{mode === 'reference' ? 'Reference' : 'Predicted'} min / max</dt><dd>{metric(mode === 'reference' ? data.summary.reference_min_c : data.summary.predicted_min_c)} / {metric(mode === 'reference' ? data.summary.reference_max_c : data.summary.predicted_max_c)} <span>°C</span></dd></div>
              <div><dt>Slice RMSE</dt><dd>{metric(data.summary.slice_rmse_c)} <span>°C</span></dd></div>
              <div><dt>Slice mean absolute error</dt><dd>{metric(data.summary.slice_mae_c)} <span>°C</span></dd></div>
              <div><dt>Slice max absolute error</dt><dd>{metric(data.summary.slice_max_abs_error_c)} <span>°C</span></dd></div>
            </dl>
            <p>{data.summary.point_count.toLocaleString('en-US')} exported samples · {currentMode.label.toLowerCase()} displayed</p>
          </section>
        </aside>
      </div>
      <footer className="thermal-viewer__footer"><p>Saved model snapshot · fixed t and z · analytic reference</p><p>Day 5 audit metrics and current-slice errors describe different sample sets.</p></footer>
    </section>
  );
}

/** Reusable view: import this component and supply the Day 6 snapshot as `data`. */
export default function ThermalSliceViewer({ data, onReload }) {
  const result = useMemo(() => {
    try { return { data: validateThermalSnapshot(data), error: null }; }
    catch (error) { return { data: null, error: error.message }; }
  }, [data]);
  if (result.error) {
    return <section className="thermal-viewer"><div className="thermal-viewer__status-card" role="alert" data-testid="snapshot-error"><h2>Snapshot unavailable</h2><p>{result.error}</p>{onReload && <button type="button" className="thermal-viewer__button" onClick={onReload}>Retry snapshot</button>}</div></section>;
  }
  return <ValidThermalSliceViewer data={result.data} onReload={onReload} />;
}
