// Data colors live in linear RGB, the same space used by Three.js vertex colors.
// The Canvas 2D legend explicitly converts the same samples back to sRGB bytes.
export const TEMPERATURE_RANGE = Object.freeze([300, 400]);

export function srgbToLinear(value) {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

export function linearToSrgb(value) {
  const bounded = Math.min(1, Math.max(0, value));
  return bounded <= 0.0031308 ? 12.92 * bounded : 1.055 * bounded ** (1 / 2.4) - 0.055;
}

function fromHex(hex) {
  return [0, 2, 4].map((offset) => srgbToLinear(Number.parseInt(hex.slice(offset, offset + 2), 16) / 255));
}

const temperatureStops = ['244c77', '248fae', 'a7d4b4', 'f4cf71', 'b54935'].map(fromHex);
const errorStops = ['f1f5fb', 'afdae6', '65b5cd', '2e7f9c', '173b57'].map(fromHex);
export const UNDER_COLOR = Object.freeze(fromHex('7550c8'));
export const OVER_COLOR = Object.freeze(fromHex('e44294'));

function sampleStops(stops, fraction) {
  const scaled = Math.min(1, Math.max(0, fraction)) * (stops.length - 1);
  const left = Math.min(stops.length - 2, Math.floor(scaled));
  const mix = scaled - left;
  return stops[left].map((channel, index) => channel + mix * (stops[left + 1][index] - channel));
}

/** Returns a linear-RGB triple. Both the mesh and legend call this function. */
export function fieldColorLinear(value, mode, errorRange = [0, 1]) {
  if (mode !== 'error') {
    if (value < TEMPERATURE_RANGE[0]) return [...UNDER_COLOR];
    if (value > TEMPERATURE_RANGE[1]) return [...OVER_COLOR];
    return sampleStops(temperatureStops, (value - 300) / 100);
  }
  const span = errorRange[1] - errorRange[0];
  return sampleStops(errorStops, span > 0 ? (value - errorRange[0]) / span : 0);
}

export function linearRgbToBytes(color) {
  return color.map((channel) => Math.round(255 * linearToSrgb(channel)));
}

export function linearRgbToCss(color) {
  return `rgb(${linearRgbToBytes(color).join(', ')})`;
}
