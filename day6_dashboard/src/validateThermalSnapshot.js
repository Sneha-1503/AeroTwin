export const MAX_SNAPSHOT_POINTS = 262144;
const SCHEMA = 'aerotwin.thermal-slice.v1';
const UNITS = 'normalized simulation units';
const HASH = /^[a-f\d]{64}$/i;

function fail(message) {
  throw new Error(`Snapshot rejected: ${message}`);
}

function object(value, label) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(`${label} must be an object.`);
  return value;
}

function number(value, label, minimum = -Infinity, maximum = Infinity) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) {
    fail(`${label} must be a finite number${minimum === 0 ? ' at least zero' : ''}.`);
  }
  return value;
}

function integer(value, label, minimum, maximum) {
  number(value, label, minimum, maximum);
  if (!Number.isSafeInteger(value)) fail(`${label} must be an integer.`);
  return value;
}

function same(actual, expected, label) {
  if (actual !== expected) fail(`${label} must be ${JSON.stringify(expected)}.`);
}

function near(actual, expected, label) {
  number(actual, label);
  if (Math.abs(actual - expected) > Math.max(1e-6, Math.abs(expected) * 1e-8)) {
    fail(`${label} does not match the exported field values.`);
  }
}

function array(value, length, label) {
  if (!Array.isArray(value) || value.length !== length) fail(`${label} must contain exactly ${length} numbers.`);
  value.forEach((entry, index) => number(entry, `${label}[${index}]`));
  return value;
}

function axis(value, length, label) {
  array(value, length, label);
  if (Math.abs(value[0]) > 1e-10 || Math.abs(value[length - 1] - 1) > 1e-10) fail(`${label} must span 0 through 1.`);
  for (let index = 0; index < length; index += 1) {
    if (value[index] < 0 || value[index] > 1 || (index && value[index] <= value[index - 1])) {
      fail(`${label} must be strictly increasing within 0 through 1.`);
    }
  }
}

/** Validate structure and cross-check numerical bookkeeping before WebGL sees it. */
export function validateThermalSnapshot(value) {
  const data = object(value, 'snapshot');
  same(data.schema_version, SCHEMA, 'schema_version');
  if (typeof data.generated_at_utc !== 'string' || !/(Z|\+00:00)$/.test(data.generated_at_utc)
      || !Number.isFinite(Date.parse(data.generated_at_utc))) fail('generated_at_utc must be a UTC timestamp.');

  const problem = object(data.problem, 'problem');
  same(problem.geometry, 'unit_cube', 'problem.geometry');
  same(problem.spatial_unit, UNITS, 'problem.spatial_unit');
  same(problem.time_unit, UNITS, 'problem.time_unit');
  same(problem.temperature_unit, 'degC', 'problem.temperature_unit');
  same(problem.alpha, 0.05, 'problem.alpha');
  same(problem.temperature_offset, 300, 'problem.temperature_offset');
  same(problem.temperature_scale, 100, 'problem.temperature_scale');

  const slice = object(data.slice, 'slice');
  same(slice.axis, 'z', 'slice.axis');
  same(slice.order, 'y_major_x_fastest', 'slice.order');
  number(slice.value, 'slice.value', 0, 1);
  number(slice.time, 'slice.time', 0, 10);
  integer(slice.nx, 'slice.nx', 2, 512);
  integer(slice.ny, 'slice.ny', 2, 512);
  const count = slice.nx * slice.ny;
  if (count > MAX_SNAPSHOT_POINTS) fail(`slice exceeds the ${MAX_SNAPSHOT_POINTS.toLocaleString('en-US')}-point viewer limit.`);
  axis(slice.x, slice.nx, 'slice.x');
  axis(slice.y, slice.ny, 'slice.y');

  const fields = object(data.fields, 'fields');
  const predicted = array(fields.predicted_temperature_c, count, 'fields.predicted_temperature_c');
  const reference = array(fields.reference_temperature_c, count, 'fields.reference_temperature_c');
  const errors = array(fields.absolute_error_c, count, 'fields.absolute_error_c');
  let predictedMin = Infinity;
  let predictedMax = -Infinity;
  let referenceMin = Infinity;
  let referenceMax = -Infinity;
  let sumError = 0;
  let sumSquaredError = 0;
  let maxError = 0;
  let below = 0;
  let above = 0;
  for (let index = 0; index < count; index += 1) {
    if (errors[index] < 0) fail(`fields.absolute_error_c[${index}] must be nonnegative.`);
    near(errors[index], Math.abs(predicted[index] - reference[index]), `fields.absolute_error_c[${index}]`);
    predictedMin = Math.min(predictedMin, predicted[index]);
    predictedMax = Math.max(predictedMax, predicted[index]);
    referenceMin = Math.min(referenceMin, reference[index]);
    referenceMax = Math.max(referenceMax, reference[index]);
    sumError += errors[index];
    sumSquaredError += errors[index] ** 2;
    maxError = Math.max(maxError, errors[index]);
    if (predicted[index] < 300) below += 1;
    if (predicted[index] > 400) above += 1;
  }
  if (!Number.isFinite(sumError) || !Number.isFinite(sumSquaredError)) fail('field magnitudes exceed safe numerical limits.');

  const ranges = object(data.color_ranges, 'color_ranges');
  array(ranges.temperature_c, 2, 'color_ranges.temperature_c');
  same(ranges.temperature_c[0], 300, 'color_ranges.temperature_c[0]');
  same(ranges.temperature_c[1], 400, 'color_ranges.temperature_c[1]');
  array(ranges.absolute_error_c, 2, 'color_ranges.absolute_error_c');
  same(ranges.absolute_error_c[0], 0, 'color_ranges.absolute_error_c[0]');
  near(ranges.absolute_error_c[1], maxError === 0 ? 1 : maxError, 'color_ranges.absolute_error_c[1]');
  if (ranges.absolute_error_c[1] <= 0) fail('the absolute error color range must have a positive upper bound.');

  const summary = object(data.summary, 'summary');
  same(summary.point_count, count, 'summary.point_count');
  const derived = {
    predicted_min_c: predictedMin,
    predicted_max_c: predictedMax,
    reference_min_c: referenceMin,
    reference_max_c: referenceMax,
    slice_mae_c: sumError / count,
    slice_rmse_c: Math.sqrt(sumSquaredError / count),
    slice_max_abs_error_c: maxError,
  };
  for (const [key, expected] of Object.entries(derived)) near(summary[key], expected, `summary.${key}`);
  same(summary.below_temperature_range_count, below, 'summary.below_temperature_range_count');
  same(summary.above_temperature_range_count, above, 'summary.above_temperature_range_count');

  const model = object(data.model, 'model');
  const audit = object(data.audit, 'audit');
  if (typeof model.checkpoint_sha256 !== 'string' || !HASH.test(model.checkpoint_sha256)) fail('model.checkpoint_sha256 must be a 64-character SHA-256 hex string.');
  if (typeof audit.checkpoint_sha256 !== 'string' || !HASH.test(audit.checkpoint_sha256) || model.checkpoint_sha256.toLowerCase() !== audit.checkpoint_sha256.toLowerCase()) {
    fail('audit and model checkpoint hashes do not match.');
  }
  if (typeof audit.report_sha256 !== 'string' || !HASH.test(audit.report_sha256)) fail('audit.report_sha256 must be a 64-character SHA-256 hex string.');
  integer(model.best_validation_step, 'model.best_validation_step', 0, Number.MAX_SAFE_INTEGER);
  same(audit.status, 'AUDIT_FINISHED', 'audit.status');
  for (const key of ['test_mae_c', 'test_rmse_c', 'uniform_pde_rms', 'initial_rmse_c', 'boundary_rmse_c']) {
    number(audit[key], `audit.${key}`, 0);
  }
  same(audit.quality_statement, 'Numerical audit completed; no engineering acceptance threshold supplied.', 'audit.quality_statement');

  const checks = object(data.rendering_checks, 'rendering_checks');
  same(checks.point_order, 'index = iy * nx + ix', 'rendering_checks.point_order');
  const centerX = Math.floor(slice.nx / 2);
  const centerY = Math.floor(slice.ny / 2);
  const center = centerY * slice.nx + centerX;
  same(checks.center_index, center, 'rendering_checks.center_index');
  array(checks.center_coordinates, 4, 'rendering_checks.center_coordinates');
  [slice.x[centerX], slice.y[centerY], slice.value, slice.time].forEach((coordinate, index) => {
    near(checks.center_coordinates[index], coordinate, `rendering_checks.center_coordinates[${index}]`);
  });
  near(checks.center_predicted_c, predicted[center], 'rendering_checks.center_predicted_c');
  near(checks.center_reference_c, reference[center], 'rendering_checks.center_reference_c');
  near(checks.center_absolute_error_c, errors[center], 'rendering_checks.center_absolute_error_c');
  number(checks.json_roundtrip_max_abs_difference_c, 'rendering_checks.json_roundtrip_max_abs_difference_c', 0);
  return data;
}
