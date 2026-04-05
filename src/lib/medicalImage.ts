import * as nifti from 'nifti-reader-js';
import * as dicomParser from 'dicom-parser';
import pako from 'pako';
import ndarray from 'ndarray';
import ops from 'ndarray-ops';

export interface ImageMetadata {
  manufacturer?: string;
  tr?: number;
  te?: number;
  flipAngle?: number;
  fov?: number;
  matrixSize?: [number, number];
  resolution?: [number, number, number];
  averages?: number;
  nex?: number;
  [key: string]: any;
}

export interface ImageData {
  data: Float32Array;
  dims: number[];
  format: 'nifti' | 'dicom';
  spacing: number[];
  metadata: ImageMetadata;
}

export async function parseFile(file: File): Promise<ImageData> {
  const buffer = await file.arrayBuffer();
  const fileName = file.name.toLowerCase();

  if (fileName.endsWith('.nii') || fileName.endsWith('.nii.gz')) {
    return parseNifti(buffer);
  } else {
    try {
      return parseDicom(buffer);
    } catch (e) {
      throw new Error('Unsupported file format or corrupted file.');
    }
  }
}

function parseNifti(buffer: ArrayBuffer): ImageData {
  let data = buffer;
  if (nifti.isCompressed(buffer)) {
    data = nifti.decompress(buffer);
  }

  if (nifti.isNIFTI(data)) {
    const header = nifti.readHeader(data);
    const image = nifti.readImage(header, data);
    
    let typedData;
    if (header.datatypeCode === nifti.NIFTI1.TYPE_UINT8) {
      typedData = new Uint8Array(image);
    } else if (header.datatypeCode === nifti.NIFTI1.TYPE_INT16) {
      typedData = new Int16Array(image);
    } else if (header.datatypeCode === nifti.NIFTI1.TYPE_INT32) {
      typedData = new Int32Array(image);
    } else if (header.datatypeCode === nifti.NIFTI1.TYPE_FLOAT32) {
      typedData = new Float32Array(image);
    } else if (header.datatypeCode === nifti.NIFTI1.TYPE_FLOAT64) {
      typedData = new Float64Array(image);
    } else {
      typedData = new Int16Array(image);
    }

    const floatData = new Float32Array(typedData.length);
    for (let i = 0; i < typedData.length; i++) {
      floatData[i] = typedData[i];
    }

    return {
      data: floatData,
      dims: header.dims.slice(1, 4),
      format: 'nifti',
      spacing: header.pixDims.slice(1, 4),
      metadata: {
        matrixSize: [header.dims[1], header.dims[2]],
        resolution: [header.pixDims[1], header.pixDims[2], header.pixDims[3]],
      }
    };
  }
  throw new Error('Not a valid NIfTI file');
}

function parseDicom(buffer: ArrayBuffer): ImageData {
  const byteArray = new Uint8Array(buffer);
  const dataSet = dicomParser.parseDicom(byteArray);
  
  const rows = dataSet.uint16('x00280010');
  const columns = dataSet.uint16('x00280011');
  const pixelDataElement = dataSet.elements['x7fe00010'];
  
  if (!pixelDataElement) throw new Error('No pixel data found in DICOM');

  const pixelData = new Int16Array(buffer, pixelDataElement.dataOffset, pixelDataElement.length / 2);
  const floatData = new Float32Array(pixelData.length);
  
  const slope = dataSet.floatString('x00281053') || 1;
  const intercept = dataSet.floatString('x00281052') || 0;

  for (let i = 0; i < pixelData.length; i++) {
    floatData[i] = pixelData[i] * slope + intercept;
  }

  // Extract Metadata with robust fallbacks
  const metadata: ImageMetadata = {
    manufacturer: dataSet.string('x00080070') || dataSet.string('x00080080') || 'Unknown',
    tr: dataSet.floatString('x00180080') || dataSet.floatString('x00180082') || parseFloat(dataSet.string('x00180080') || '0'),
    te: dataSet.floatString('x00180081') || parseFloat(dataSet.string('x00180081') || '0'),
    flipAngle: dataSet.floatString('x00181314') || parseFloat(dataSet.string('x00181314') || '0'),
    fov: dataSet.floatString('x00181100') || dataSet.floatString('x00181101') || dataSet.floatString('x00181310'),
    matrixSize: [columns, rows],
    averages: dataSet.floatString('x00180083') || dataSet.floatString('x00180084') || dataSet.floatString('x00181310'),
    nex: dataSet.floatString('x00180083') || dataSet.floatString('x00180084'),
  };

  // Try to find FOV in other tags if missing
  if (!metadata.fov) {
    const fieldOfView = dataSet.floatString('x00181100');
    if (fieldOfView) metadata.fov = fieldOfView;
  }

  const pixelSpacingStr = dataSet.string('x00280030');
  const pixelSpacing = pixelSpacingStr ? pixelSpacingStr.split('\\').map(Number) : [1, 1];
  
  // Calculate FOV from spacing if missing
  if (!metadata.fov && pixelSpacing.length >= 2) {
    metadata.fov = Math.max(pixelSpacing[0] * columns, pixelSpacing[1] * rows);
  }

  const sliceThickness = dataSet.floatString('x00180050') || dataSet.floatString('x00180088') || 1;
  metadata.resolution = [pixelSpacing[0], pixelSpacing[1], sliceThickness];

  return {
    data: floatData,
    dims: [columns, rows, 1],
    format: 'dicom',
    spacing: [pixelSpacing[0], pixelSpacing[1], sliceThickness],
    metadata
  };
}

export type ViewOrientation = 'axial' | 'sagittal' | 'coronal' | '3d';

export function getSlice(data: Float32Array, dims: number[], orientation: ViewOrientation, sliceIdx: number): { slice: Float32Array, width: number, height: number } {
  const [w, h, s] = dims;
  let sliceWidth = 0;
  let sliceHeight = 0;
  let sliceData: Float32Array;

  if (orientation === 'axial') {
    sliceWidth = w;
    sliceHeight = h;
    const sliceSize = w * h;
    const start = Math.min(sliceIdx, s - 1) * sliceSize;
    sliceData = data.slice(start, start + sliceSize);
  } else if (orientation === 'sagittal') {
    // Sagittal: YZ plane at fixed X
    // X is sliceIdx
    sliceWidth = h;
    sliceHeight = s;
    sliceData = new Float32Array(h * s);
    const x = Math.min(sliceIdx, w - 1);
    for (let z = 0; z < s; z++) {
      for (let y = 0; y < h; y++) {
        sliceData[z * h + y] = data[z * (w * h) + y * w + x];
      }
    }
  } else if (orientation === 'coronal') {
    // Coronal: XZ plane at fixed Y
    // Y is sliceIdx
    sliceWidth = w;
    sliceHeight = s;
    sliceData = new Float32Array(w * s);
    const y = Math.min(sliceIdx, h - 1);
    for (let z = 0; z < s; z++) {
      for (let x = 0; x < w; x++) {
        sliceData[z * w + x] = data[z * (w * h) + y * w + x];
      }
    }
  } else {
    return { slice: new Float32Array(0), width: 0, height: 0 };
  }

  return { slice: sliceData, width: sliceWidth, height: sliceHeight };
}

export function getObliqueSlice(
  data: Float32Array, 
  dims: number[], 
  spacing: number[],
  angles: { x: number, y: number, z: number }, 
  sliceIdx: number
): { slice: Float32Array, width: number, height: number } {
  const [w, h, s] = dims;
  const [sx, sy, sz] = spacing;
  
  // Physical dimensions
  const physW = w * sx;
  const physH = h * sy;
  const physS = s * sz;
  
  // Use the minimum spacing to determine the output resolution (highest detail)
  const minSpacing = Math.min(sx, sy, sz) || 1;
  const physSize = Math.max(physW, physH, physS);
  
  // Calculate output pixel dimensions based on physical size and minimum spacing
  const outW = Math.ceil(physSize / minSpacing);
  const outH = Math.ceil(physSize / minSpacing);
  const sliceData = new Float32Array(outW * outH);

  // Convert angles to radians
  const rx = (angles.x * Math.PI) / 180;
  const ry = (angles.y * Math.PI) / 180;
  const rz = (angles.z * Math.PI) / 180;

  // Rotation matrices
  const cosX = Math.cos(rx), sinX = Math.sin(rx);
  const cosY = Math.cos(ry), sinY = Math.sin(ry);
  const cosZ = Math.cos(rz), sinZ = Math.sin(rz);

  // Combined rotation matrix (ZYX order)
  const m00 = cosY * cosZ;
  const m01 = -cosY * sinZ;
  const m02 = sinY;
  const m10 = sinX * sinY * cosZ + cosX * sinZ;
  const m11 = -sinX * sinY * sinZ + cosX * cosZ;
  const m12 = -sinX * cosY;
  const m20 = -cosX * sinY * cosZ + sinX * sinZ;
  const m21 = cosX * sinY * sinZ + sinX * cosZ;
  const m22 = cosX * cosY;

  const centerPhysX = physW / 2;
  const centerPhysY = physH / 2;
  const centerPhysZ = physS / 2;

  // Depth offset based on sliceIdx (in physical units)
  const depthOffset = (sliceIdx - s / 2) * sz;

  const wh = w * h;

  for (let j = 0; j < outH; j++) {
    for (let i = 0; i < outW; i++) {
      // Coordinates in the slice plane (centered, in mm)
      const px = (i - outW / 2) * minSpacing;
      const py = (j - outH / 2) * minSpacing;
      const pz = depthOffset;

      // Rotate point in physical space
      const tx = m00 * px + m01 * py + m02 * pz + centerPhysX;
      const ty = m10 * px + m11 * py + m12 * pz + centerPhysY;
      const tz = m20 * px + m21 * py + m22 * pz + centerPhysZ;

      // Convert back to pixel indices (float for interpolation)
      const fx = tx / sx;
      const fy = ty / sy;
      const fz = tz / sz;

      const ix = Math.floor(fx);
      const iy = Math.floor(fy);
      const iz = Math.floor(fz);

      // Trilinear interpolation (simplified to nearest neighbor for performance if needed, 
      // but let's try to at least do basic bounds check and sampling)
      if (ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1 && iz >= 0 && iz < s - 1) {
        // Basic trilinear interpolation
        const dx = fx - ix;
        const dy = fy - iy;
        const dz = fz - iz;

        const i000 = iz * wh + iy * w + ix;
        const i100 = i000 + 1;
        const i010 = i000 + w;
        const i110 = i000 + w + 1;
        const i001 = i000 + wh;
        const i101 = i001 + 1;
        const i011 = i001 + w;
        const i111 = i001 + w + 1;

        const v000 = data[i000];
        const v100 = data[i100];
        const v010 = data[i010];
        const v110 = data[i110];
        const v001 = data[i001];
        const v101 = data[i101];
        const v011 = data[i011];
        const v111 = data[i111];

        const res = v000 * (1 - dx) * (1 - dy) * (1 - dz) +
                    v100 * dx * (1 - dy) * (1 - dz) +
                    v010 * (1 - dx) * dy * (1 - dz) +
                    v110 * dx * dy * (1 - dz) +
                    v001 * (1 - dx) * (1 - dy) * dz +
                    v101 * dx * (1 - dy) * dz +
                    v011 * (1 - dx) * dy * dz +
                    v111 * dx * dy * dz;

        sliceData[j * outW + i] = res;
      } else if (ix >= 0 && ix < w && iy >= 0 && iy < h && iz >= 0 && iz < s) {
        // Fallback to nearest neighbor at boundaries
        sliceData[j * outW + i] = data[iz * wh + iy * w + ix];
      } else {
        sliceData[j * outW + i] = 0;
      }
    }
  }

  return { slice: sliceData, width: outW, height: outH };
}

// Colormap Definitions
export type ColormapType = 'grayscale' | 'jet' | 'hot' | 'cool' | 'viridis' | 'plasma' | 'custom';

export function applyColormap(
  value: number, 
  type: ColormapType, 
  customColors?: { start: [number, number, number], end: [number, number, number] }
): [number, number, number] {
  // value is 0-255
  const v = value / 255;
  
  if (type === 'custom' && customColors) {
    const { start, end } = customColors;
    return [
      Math.round(start[0] + (end[0] - start[0]) * v),
      Math.round(start[1] + (end[1] - start[1]) * v),
      Math.round(start[2] + (end[2] - start[2]) * v)
    ];
  }
  
  switch (type) {
    case 'jet':
      return [
        Math.max(0, Math.min(255, Math.round(255 * Math.min(Math.max(1.5 - Math.abs(v * 4 - 3), 0), 1)))),
        Math.max(0, Math.min(255, Math.round(255 * Math.min(Math.max(1.5 - Math.abs(v * 4 - 2), 0), 1)))),
        Math.max(0, Math.min(255, Math.round(255 * Math.min(Math.max(1.5 - Math.abs(v * 4 - 1), 0), 1))))
      ];
    case 'hot':
      return [
        Math.max(0, Math.min(255, Math.round(255 * Math.min(v * 3, 1)))),
        Math.max(0, Math.min(255, Math.round(255 * Math.min(Math.max(v * 3 - 1, 0), 1)))),
        Math.max(0, Math.min(255, Math.round(255 * Math.min(Math.max(v * 3 - 2, 0), 1))))
      ];
    case 'cool':
      return [
        Math.round(255 * v),
        Math.round(255 * (1 - v)),
        255
      ];
    case 'viridis': // Simplified approximation
      return [
        Math.round(255 * (0.267 + 0.6 * v)),
        Math.round(255 * (0.004 + 0.8 * v)),
        Math.round(255 * (0.329 + 0.4 * (1 - v)))
      ];
    case 'plasma':
      return [
        Math.round(255 * (0.05 + 0.9 * v)),
        Math.round(255 * (0.02 + 0.5 * v)),
        Math.round(255 * (0.5 + 0.4 * (1 - v)))
      ];
    case 'grayscale':
    default:
      return [value, value, value];
  }
}

// Image Processing Functions

export function applyContrast(data: Float32Array, min: number, max: number): Uint8ClampedArray {
  const output = new Uint8ClampedArray(data.length);
  const range = max - min || 1;

  for (let i = 0; i < data.length; i++) {
    let val = ((data[i] - min) / range) * 255;
    output[i] = Math.max(0, Math.min(255, val));
  }
  return output;
}

export function gaussianBlur(data: Float32Array, width: number, height: number, sigma: number): Float32Array {
  if (sigma <= 0) return new Float32Array(data);
  
  const output = new Float32Array(data.length);
  const kernelSize = Math.ceil(sigma * 3) * 2 + 1;
  const kernel = new Float32Array(kernelSize);
  const half = Math.floor(kernelSize / 2);
  
  let sum = 0;
  for (let i = 0; i < kernelSize; i++) {
    const x = i - half;
    kernel[i] = Math.exp(-(x * x) / (2 * sigma * sigma));
    sum += kernel[i];
  }
  for (let i = 0; i < kernelSize; i++) kernel[i] /= sum;

  // Horizontal pass
  const temp = new Float32Array(data.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let val = 0;
      for (let k = 0; k < kernelSize; k++) {
        const kx = Math.max(0, Math.min(width - 1, x + k - half));
        val += data[y * width + kx] * kernel[k];
      }
      temp[y * width + x] = val;
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      let val = 0;
      for (let k = 0; k < kernelSize; k++) {
        const ky = Math.max(0, Math.min(height - 1, y + k - half));
        val += temp[ky * width + x] * kernel[k];
      }
      output[y * width + x] = val;
    }
  }

  return output;
}

/**
 * ROF (Rudin-Osher-Fatemi) Total Variation Denoising
 * Simplified Chambolle's algorithm
 */
export function rofDenoise(data: Float32Array, width: number, height: number, lambda: number, iterations: number = 20): Float32Array {
  const n = data.length;
  const p = new Float32Array(n * 2); // Dual variables [px, py]
  const divP = new Float32Array(n);
  const tau = 0.25; // Step size

  for (let iter = 0; iter < iterations; iter++) {
    // Compute divergence of p
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const px = p[idx * 2];
        const py = p[idx * 2 + 1];
        const px_prev = x > 0 ? p[(idx - 1) * 2] : 0;
        const py_prev = y > 0 ? p[(idx - width) * 2 + 1] : 0;
        divP[idx] = (px - px_prev) + (py - py_prev);
      }
    }

    // Update p
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        
        // Gradient of (divP - data/lambda)
        const val = divP[idx] - data[idx] / lambda;
        const gradX = x < width - 1 ? (divP[idx + 1] - data[idx + 1] / lambda) - val : 0;
        const gradY = y < height - 1 ? (divP[idx + width] - data[idx + width] / lambda) - val : 0;
        
        const newPx = p[idx * 2] + tau * gradX;
        const newPy = p[idx * 2 + 1] + tau * gradY;
        const norm = Math.max(1, Math.sqrt(newPx * newPx + newPy * newPy));
        
        p[idx * 2] = newPx / norm;
        p[idx * 2 + 1] = newPy / norm;
      }
    }
  }

  // Final solution: u = f - lambda * div(p)
  const result = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const px = p[idx * 2];
      const py = p[idx * 2 + 1];
      const px_prev = x > 0 ? p[(idx - 1) * 2] : 0;
      const py_prev = y > 0 ? p[(idx - width) * 2 + 1] : 0;
      const div = (px - px_prev) + (py - py_prev);
      result[idx] = data[idx] - lambda * div;
    }
  }

  return result;
}
