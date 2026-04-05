import React, { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { Upload, Sliders, Activity, Layers, Download, RefreshCw, Info, Sun, Moon, ZoomIn, ZoomOut, Move, FileDown, CheckCircle2, XCircle, Palette, Layout, Settings, Box, Eye, Maximize2, Brain } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { parseFile, ImageData, applyContrast, gaussianBlur, rofDenoise, applyColormap, ColormapType, ViewOrientation, getSlice, getObliqueSlice } from './lib/medicalImage';
import UTIF from 'utif';

export default function App() {
  const [imageData, setImageData] = useState<ImageData | null>(null);
  const [imageStats, setImageStats] = useState({ min: 0, max: 1000 });
  const [currentSlice, setCurrentSlice] = useState(0);
  const [viewMode, setViewMode] = useState<ViewOrientation | 'oblique'>('axial');
  const [rotation, setRotation] = useState({ x: 0, y: 0, z: 0 });
  
  // Contrast State
  const [windowMin, setWindowMin] = useState(0);
  const [windowMax, setWindowMax] = useState(400);
  
  // Denoising State
  const [denoiseType, setDenoiseType] = useState<'none' | 'gaussian' | 'rof'>('none');
  const [denoiseParams, setDenoiseParams] = useState({ sigma: 1, lambda: 0.1 });
  
  // Appearance State
  const [colormap, setColormap] = useState<ColormapType>('grayscale');
  const [customColors, setCustomColors] = useState<{ start: [number, number, number], end: [number, number, number] }>({
    start: [0, 0, 0],
    end: [255, 255, 0] // Default black to yellow
  });
  const [showColorBar, setShowColorBar] = useState(true);
  const [colorBarPos, setColorBarPos] = useState<'left' | 'right' | 'top' | 'bottom'>('right');
  const [colorBarConfig, setColorBarConfig] = useState({
    labels: 5,
    fontSize: 12,
    decimals: 1
  });

  // Pan & Zoom State
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  
  // Processing & Export State
  const [isProcessing, setIsProcessing] = useState(false);
  const [processedSlice, setProcessedSlice] = useState<Float32Array | null>(null);
  const [exportFormat, setExportFormat] = useState<'png' | 'jpg' | 'tif' | 'svg'>('png');
  const [exportSlices, setExportSlices] = useState('current');
  const [exportStatus, setExportStatus] = useState<{ type: 'idle' | 'success' | 'error', msg?: string }>({ type: 'idle' });
  const [lastDirectoryHandle, setLastDirectoryHandle] = useState<any>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const colorBarCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const resetSettings = useCallback(() => {
    if (!imageData) return;
    setWindowMin(imageStats.min);
    setWindowMax(imageStats.max);
    setDenoiseType('none');
    setDenoiseParams({ sigma: 1, lambda: 0.1 });
    setColormap('grayscale');
    setZoom(1);
    setOffset({ x: 0, y: 0 });
    setViewMode('axial');
    setRotation({ x: 0, y: 0, z: 0 });
  }, [imageData, imageStats]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      setIsProcessing(true);
      const data = await parseFile(file);
      setImageData(data);
      setCurrentSlice(Math.floor(data.dims[2] / 2));
      
      let min = Infinity, max = -Infinity;
      for (let i = 0; i < data.data.length; i++) {
        if (data.data[i] < min) min = data.data[i];
        if (data.data[i] > max) max = data.data[i];
      }
      
      const stats = { min, max };
      setImageStats(stats);
      setWindowMin(min);
      setWindowMax(max);
      setZoom(1);
      setOffset({ x: 0, y: 0 });
      
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Error loading file');
    } finally {
      setIsProcessing(false);
    }
  };

  const currentSliceDims = useMemo(() => {
    if (!imageData) return { w: 0, h: 0, s: 0 };
    const [w, h, s] = imageData.dims;
    if (viewMode === 'axial') return { w, h, s };
    if (viewMode === 'sagittal') return { w: h, h: s, s: w };
    if (viewMode === 'coronal') return { w, h: s, s: h };
    if (viewMode === 'oblique') {
      const [sx, sy, sz] = imageData.spacing;
      const minSpacing = Math.min(sx, sy, sz) || 1;
      const physSize = Math.max(w * sx, h * sy, s * sz);
      const size = Math.ceil(physSize / minSpacing);
      return { w: size, h: size, s: s };
    }
    return { w: 0, h: 0, s: 0 };
  }, [imageData, viewMode]);

  const displayAspectRatio = useMemo(() => {
    if (!imageData) return 1;
    const [sx, sy, sz] = imageData.spacing;
    const { w, h } = currentSliceDims;
    if (w === 0 || h === 0) return 1;
    
    if (viewMode === 'axial') return (w * sx) / (h * sy);
    if (viewMode === 'sagittal') return (w * sy) / (h * sz);
    if (viewMode === 'coronal') return (w * sx) / (h * sz);
    if (viewMode === 'oblique') return 1;
    return 1;
  }, [imageData, viewMode, currentSliceDims]);

  const updateProcessedSlice = useCallback(() => {
    if (!imageData) return;
    
    let rawSlice: Float32Array;
    let w: number, h: number;

    if (viewMode === 'oblique') {
      const result = getObliqueSlice(imageData.data, imageData.dims, imageData.spacing, rotation, currentSlice);
      rawSlice = result.slice;
      w = result.width;
      h = result.height;
    } else {
      const result = getSlice(imageData.data, imageData.dims, viewMode as ViewOrientation, currentSlice);
      rawSlice = result.slice;
      w = result.width;
      h = result.height;
    }

    if (!rawSlice || rawSlice.length === 0) return;

    let processed: Float32Array;

    if (denoiseType === 'gaussian') {
      processed = gaussianBlur(rawSlice, w, h, denoiseParams.sigma);
    } else if (denoiseType === 'rof') {
      processed = rofDenoise(rawSlice, w, h, denoiseParams.lambda);
    } else {
      processed = rawSlice;
    }

    setProcessedSlice(processed);
  }, [imageData, currentSlice, denoiseType, denoiseParams, viewMode, rotation]);

  useEffect(() => {
    if (!imageData) return;
    const { s } = currentSliceDims;
    if (currentSlice >= s) setCurrentSlice(Math.floor(s / 2));
  }, [viewMode, imageData, currentSliceDims]);

  useEffect(() => {
    updateProcessedSlice();
  }, [updateProcessedSlice, rotation]);

  useEffect(() => {
    if (!processedSlice || !canvasRef.current || !imageData) return;

    const { w, h } = currentSliceDims;
    const canvas = canvasRef.current;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const realMin = Math.min(windowMin, windowMax);
    const realMax = Math.max(windowMin, windowMax);
    const contrastData = applyContrast(processedSlice, realMin, realMax);
    const imgData = ctx.createImageData(w, h);
    
    for (let i = 0; i < contrastData.length; i++) {
      const val = contrastData[i];
      const [r, g, b] = applyColormap(val, colormap, customColors);
      imgData.data[i * 4] = r;
      imgData.data[i * 4 + 1] = g;
      imgData.data[i * 4 + 2] = b;
      imgData.data[i * 4 + 3] = 255;
    }

    ctx.putImageData(imgData, 0, 0);
  }, [processedSlice, windowMin, windowMax, imageData, colormap, currentSliceDims, viewMode]);

  // Color Bar Rendering
  useEffect(() => {
    if (!colorBarCanvasRef.current || !showColorBar) return;
    const canvas = colorBarCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const isVertical = colorBarPos === 'left' || colorBarPos === 'right';
    canvas.width = isVertical ? 60 : 300;
    canvas.height = isVertical ? 300 : 60;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const barWidth = isVertical ? 20 : 250;
    const barHeight = isVertical ? 250 : 20;
    const startX = isVertical ? 5 : 25;
    const startY = isVertical ? 25 : 5;

    // Draw Gradient
    for (let i = 0; i < (isVertical ? barHeight : barWidth); i++) {
      const v = isVertical ? (1 - i / barHeight) : (i / barWidth);
      const [r, g, b] = applyColormap(v * 255, colormap, customColors);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      if (isVertical) {
        ctx.fillRect(startX, startY + i, barWidth, 1);
      } else {
        ctx.fillRect(startX + i, startY, 1, barHeight);
      }
    }

    // Draw Labels
    ctx.fillStyle = '#9ca3af';
    ctx.font = `${colorBarConfig.fontSize}px Arial, sans-serif`;
    ctx.textAlign = isVertical ? 'left' : 'center';
    ctx.textBaseline = isVertical ? 'middle' : 'top';

    const numLabels = colorBarConfig.labels;
    for (let i = 0; i < numLabels; i++) {
      const t = i / (numLabels - 1);
      const val = windowMin + (windowMax - windowMin) * t;
      const label = val.toFixed(colorBarConfig.decimals);
      
      if (isVertical) {
        const y = startY + barHeight * (1 - t);
        ctx.fillText(label, startX + barWidth + 5, y);
      } else {
        const x = startX + barWidth * t;
        ctx.fillText(label, x, startY + barHeight + 5);
      }
    }
  }, [showColorBar, colorBarPos, colormap, windowMin, windowMax, colorBarConfig]);

  // Interaction Handlers
  const handleMouseDown = (e: React.MouseEvent) => {
    if (!imageData || e.button !== 0) return;
    setIsDragging(true);
    setDragStart({ x: e.clientX - offset.x, y: e.clientY - offset.y });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isDragging) return;
    setOffset({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
  };

  const handleMouseUp = () => setIsDragging(false);

  const handleExport = async () => {
    if (!imageData) return;
    setIsProcessing(true);
    setExportStatus({ type: 'idle' });

    try {
      const slicesToExport = (exportSlices.toLowerCase() === 'current' ? [currentSlice] : 
        exportSlices.split(',').flatMap(p => {
          if (p.includes('-')) {
            const [s, e] = p.split('-').map(n => parseInt(n.trim()) - 1);
            return Array.from({length: e - s + 1}, (_, i) => s + i);
          }
          return [parseInt(p.trim()) - 1];
        })).filter(n => !isNaN(n) && n >= 0 && n < currentSliceDims.s);

      if (slicesToExport.length === 0) throw new Error('Invalid slice selection');

      const tempCanvas = document.createElement('canvas');
      const ctx = tempCanvas.getContext('2d', { willReadFrequently: true })!;

      // Check for File System Access API support
      const canUsePicker = 'showSaveFilePicker' in window;
      let directoryHandle = lastDirectoryHandle;

      // If multiple slices and we want to "remember path", we might want a directory
      if (slicesToExport.length > 1 && canUsePicker && !directoryHandle) {
        try {
          directoryHandle = await (window as any).showDirectoryPicker();
          setLastDirectoryHandle(directoryHandle);
        } catch (e) {
          console.warn('Directory picker cancelled or failed', e);
        }
      }

      for (const idx of slicesToExport) {
        let rawSlice: Float32Array;
        let w: number, h: number;

        if (viewMode === 'oblique') {
          const result = getObliqueSlice(imageData.data, imageData.dims, imageData.spacing, rotation, idx);
          rawSlice = result.slice;
          w = result.width;
          h = result.height;
        } else {
          const result = getSlice(imageData.data, imageData.dims, viewMode as ViewOrientation, idx);
          rawSlice = result.slice;
          w = result.width;
          h = result.height;
        }

        if (!rawSlice || rawSlice.length === 0) continue;

        tempCanvas.width = w;
        tempCanvas.height = h;

        let processed: Float32Array;
        if (denoiseType === 'gaussian') processed = gaussianBlur(rawSlice, w, h, denoiseParams.sigma);
        else if (denoiseType === 'rof') processed = rofDenoise(rawSlice, w, h, denoiseParams.lambda);
        else processed = rawSlice;

        const realMin = Math.min(windowMin, windowMax);
        const realMax = Math.max(windowMin, windowMax);
        const contrastData = applyContrast(processed, realMin, realMax);
        const imgData = ctx.createImageData(w, h);
        for (let i = 0; i < contrastData.length; i++) {
          const [r, g, b] = applyColormap(contrastData[i], colormap, customColors);
          imgData.data[i * 4] = r;
          imgData.data[i * 4 + 1] = g;
          imgData.data[i * 4 + 2] = b;
          imgData.data[i * 4 + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);

        // Draw Color Bar on Export if enabled
        if (showColorBar && colorBarCanvasRef.current) {
          const cbCanvas = colorBarCanvasRef.current;
          const padding = 10;
          
          // Calculate scale if image is too small
          let scale = 1;
          if (cbCanvas.width > w - padding * 2) scale = Math.min(scale, (w - padding * 2) / cbCanvas.width);
          if (cbCanvas.height > h - padding * 2) scale = Math.min(scale, (h - padding * 2) / cbCanvas.height);
          
          const scaledW = cbCanvas.width * scale;
          const scaledH = cbCanvas.height * scale;

          let cbX = 0, cbY = 0;

          if (colorBarPos === 'right') {
            cbX = w - scaledW - padding;
            cbY = (h - scaledH) / 2;
          } else if (colorBarPos === 'left') {
            cbX = padding;
            cbY = (h - scaledH) / 2;
          } else if (colorBarPos === 'top') {
            cbX = (w - scaledW) / 2;
            cbY = padding;
          } else { // bottom
            cbX = (w - scaledW) / 2;
            cbY = h - scaledH - padding;
          }

          // Ensure color bar stays within bounds
          cbX = Math.max(0, Math.min(cbX, w - scaledW));
          cbY = Math.max(0, Math.min(cbY, h - scaledH));

          ctx.drawImage(cbCanvas, 0, 0, cbCanvas.width, cbCanvas.height, cbX, cbY, scaledW, scaledH);
        }

        let blob: Blob;
        const mimeType = exportFormat === 'tif' ? 'image/tiff' : 
                         exportFormat === 'jpg' ? 'image/jpeg' : 
                         exportFormat === 'svg' ? 'image/svg+xml' : 'image/png';

        if (exportFormat === 'tif') {
          const rgba = ctx.getImageData(0, 0, w, h).data;
          // Ensure we have a clean Uint8Array for UTIF
          const uint8Rgba = new Uint8Array(rgba);
          // encodeImage is more robust for single frames
          const tiffBuffer = UTIF.encodeImage(uint8Rgba, w, h);
          blob = new Blob([tiffBuffer], { type: 'image/tiff' });
        } else if (exportFormat === 'svg') {
          const b64 = tempCanvas.toDataURL('image/png');
          const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><image href="${b64}" width="${w}" height="${h}"/></svg>`;
          blob = new Blob([svg], { type: 'image/svg+xml' });
        } else {
          blob = await new Promise<Blob>(resolve => tempCanvas.toBlob(b => resolve(b!), mimeType, 0.9));
        }

        const fileName = `mri_lens_slice_${idx + 1}.${exportFormat}`;

        // Try to use File System Access API
        let saved = false;
        if (canUsePicker) {
          try {
            if (directoryHandle) {
              const fileHandle = await directoryHandle.getFileHandle(fileName, { create: true });
              const writable = await fileHandle.createWritable();
              await writable.write(blob);
              await writable.close();
              saved = true;
            } else if (slicesToExport.length === 1) {
              const fileHandle = await (window as any).showSaveFilePicker({
                suggestedName: fileName,
                types: [{
                  description: `${exportFormat.toUpperCase()} Image`,
                  accept: { [mimeType]: [`.${exportFormat}`] }
                }]
              });
              const writable = await fileHandle.createWritable();
              await writable.write(blob);
              await writable.close();
              saved = true;
            }
          } catch (e) {
            if ((e as Error).name === 'AbortError') {
              setIsProcessing(false);
              return; // User cancelled
            }
            console.error('Picker error, falling back to download', e);
          }
        }

        if (!saved) {
          const dataUrl = URL.createObjectURL(blob);
          const link = document.createElement('a');
          link.href = dataUrl;
          link.download = fileName;
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);
          URL.revokeObjectURL(dataUrl);
        }
      }
      setExportStatus({ type: 'success', msg: `Exported ${slicesToExport.length} slice(s)` });
    } catch (err) {
      console.error('Export error:', err);
      setExportStatus({ type: 'error', msg: err instanceof Error ? err.message : 'Export failed' });
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 font-sans selection:bg-blue-500/30">
      {/* Header */}
      <header className="border-b border-neutral-800 bg-neutral-900/50 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-br from-orange-600 to-red-900 rounded-xl flex items-center justify-center shadow-lg shadow-orange-900/20 overflow-hidden border border-orange-500/30">
              <Brain className="w-6 h-6 text-yellow-200 drop-shadow-[0_0_8px_rgba(251,191,36,0.5)]" />
            </div>
            <div>
              <h1 className="font-bold text-lg tracking-tight">MRI Lens</h1>
              <p className="text-[10px] text-neutral-400 font-medium uppercase tracking-wider">Simple MRI Image Tool • Author: Hongyi Yang</p>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            <button onClick={() => fileInputRef.current?.click()} className="flex items-center gap-2 bg-neutral-800 hover:bg-neutral-700 px-4 py-2 rounded-lg transition-all text-sm font-medium">
              <Upload className="w-4 h-4" />
              <span>Upload Data</span>
            </button>
            <input type="file" ref={fileInputRef} onChange={handleFileUpload} className="hidden" accept=".nii,.gz,.dcm" />
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Sidebar Controls */}
        <div className="lg:col-span-4 space-y-3">
          {/* Contrast & Colormap */}
          <section className="bg-neutral-900 border border-neutral-800 rounded-xl p-3 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-orange-400">
                <Sun className="w-3.5 h-3.5" />
                <h2 className="text-[11px] font-bold uppercase tracking-wider">Contrast & Color</h2>
              </div>
              <button onClick={resetSettings} className="text-[9px] bg-neutral-800 hover:bg-neutral-700 px-1.5 py-0.5 rounded border border-neutral-700 text-neutral-400 transition-colors flex items-center gap-1">
                <RefreshCw className="w-2.5 h-2.5" /> RESET
              </button>
            </div>
            
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <div className="space-y-1">
                  <label className="text-[9px] text-neutral-500 uppercase font-bold">Min Value</label>
                  <input 
                    type="number" 
                    value={windowMin} 
                    onChange={(e) => setWindowMin(Number(e.target.value))} 
                    className="w-full bg-neutral-800 border border-neutral-700 rounded px-2 py-1 text-xs text-blue-300 focus:outline-none focus:border-blue-500 transition-colors"
                    step="any"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[9px] text-neutral-500 uppercase font-bold">Max Value</label>
                  <input 
                    type="number" 
                    value={windowMax} 
                    onChange={(e) => setWindowMax(Number(e.target.value))} 
                    className="w-full bg-neutral-800 border border-neutral-700 rounded px-2 py-1 text-xs text-blue-300 focus:outline-none focus:border-blue-500 transition-colors"
                    step="any"
                  />
                </div>
              </div>
              <div className="flex justify-between items-center px-1">
                <span className="text-[9px] text-neutral-500 font-mono">Range: {imageStats.min.toFixed(1)} - {imageStats.max.toFixed(1)}</span>
              </div>
            </div>

            <div className="space-y-2 pt-2 border-t border-neutral-800">
              <label className="text-[9px] text-neutral-500 uppercase font-bold flex items-center gap-1"><Palette className="w-2.5 h-2.5" /> Colormap</label>
              <div className="grid grid-cols-3 gap-1">
                {['grayscale', 'jet', 'hot', 'cool', 'viridis', 'custom'].map(m => (
                  <button key={m} onClick={() => setColormap(m as any)} className={`py-1 rounded text-[9px] font-bold transition-all border ${colormap === m ? 'bg-orange-500/10 border-orange-500 text-orange-400' : 'bg-neutral-800 border-transparent text-neutral-500'}`}>
                    {m.toUpperCase()}
                  </button>
                ))}
              </div>
              
              {colormap === 'custom' && (
                <div className="grid grid-cols-2 gap-2 mt-1 p-1.5 bg-neutral-800/50 rounded border border-neutral-800 animate-in fade-in slide-in-from-top-1">
                  <div className="space-y-1">
                    <label className="text-[8px] text-neutral-500 uppercase">Start</label>
                    <input type="color" value={`#${customColors.start.map(c => c.toString(16).padStart(2, '0')).join('')}`} onChange={(e) => {
                      const hex = e.target.value.substring(1);
                      const r = parseInt(hex.substring(0, 2), 16);
                      const g = parseInt(hex.substring(2, 4), 16);
                      const b = parseInt(hex.substring(4, 6), 16);
                      setCustomColors({ ...customColors, start: [r, g, b] });
                    }} className="w-full h-5 bg-transparent cursor-pointer rounded overflow-hidden border-none" />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[8px] text-neutral-500 uppercase">End</label>
                    <input type="color" value={`#${customColors.end.map(c => c.toString(16).padStart(2, '0')).join('')}`} onChange={(e) => {
                      const hex = e.target.value.substring(1);
                      const r = parseInt(hex.substring(0, 2), 16);
                      const g = parseInt(hex.substring(2, 4), 16);
                      const b = parseInt(hex.substring(4, 6), 16);
                      setCustomColors({ ...customColors, end: [r, g, b] });
                    }} className="w-full h-5 bg-transparent cursor-pointer rounded overflow-hidden border-none" />
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Viewport Controls (Zoom & Pan) */}
          <section className="bg-neutral-900 border border-neutral-800 rounded-xl p-3 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-blue-400">
              <ZoomIn className="w-3.5 h-3.5" />
              <h2 className="text-[11px] font-bold uppercase tracking-wider">Viewport Controls</h2>
            </div>
            
            <div className="space-y-2">
              <div className="flex justify-between text-[10px] font-mono text-neutral-400">
                <span>Zoom Level</span>
                <div className="flex items-center gap-1">
                  <input type="number" value={Math.round(zoom * 100)} onChange={(e) => setZoom(Number(e.target.value) / 100)} className="w-12 bg-neutral-800 border border-neutral-700 rounded px-1 text-right text-blue-300" />
                  <span>%</span>
                </div>
              </div>
              <input type="range" min="10" max="1000" step="10" value={zoom * 100} onChange={(e) => setZoom(Number(e.target.value) / 100)} className="w-full h-1 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-blue-500" />
              
              {viewMode === 'oblique' && (
                <div className="space-y-2 pt-2 border-t border-neutral-800 animate-in fade-in slide-in-from-top-1">
                  <label className="text-[9px] text-neutral-500 uppercase font-bold">Rotation Angles</label>
                  <div className="grid grid-cols-3 gap-2">
                    {['x', 'y', 'z'].map(axis => (
                      <div key={axis} className="space-y-1">
                        <label className="text-[8px] text-neutral-400 uppercase">{axis}-Axis</label>
                        <input 
                          type="number" 
                          value={rotation[axis as keyof typeof rotation]} 
                          onChange={(e) => setRotation({ ...rotation, [axis]: Number(e.target.value) })} 
                          className="w-full bg-neutral-800 border border-neutral-700 rounded px-1 py-0.5 text-[10px] text-blue-300"
                        />
                        <input 
                          type="range" 
                          min="-180" 
                          max="180" 
                          value={rotation[axis as keyof typeof rotation]} 
                          onChange={(e) => setRotation({ ...rotation, [axis]: Number(e.target.value) })} 
                          className="w-full h-1 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-blue-500"
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <button onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }); setRotation({ x: 0, y: 0, z: 0 }); }} className="w-full py-1.5 bg-neutral-800 hover:bg-neutral-700 rounded text-[9px] font-bold text-neutral-400 border border-neutral-700 transition-colors">
                RESET VIEW
              </button>
            </div>
          </section>

          {/* Color Bar Config */}
          <section className="bg-neutral-900 border border-neutral-800 rounded-xl p-3 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-emerald-400">
                <Layout className="w-3.5 h-3.5" />
                <h2 className="text-[11px] font-bold uppercase tracking-wider">Color Bar</h2>
              </div>
              <button onClick={() => setShowColorBar(!showColorBar)} className={`text-[9px] px-1.5 py-0.5 rounded border transition-colors ${showColorBar ? 'bg-emerald-500/10 border-emerald-500 text-emerald-400' : 'bg-neutral-800 border-neutral-700 text-neutral-500'}`}>
                {showColorBar ? 'ON' : 'OFF'}
              </button>
            </div>

            {showColorBar && (
              <div className="space-y-2 animate-in fade-in slide-in-from-top-1">
                <div className="grid grid-cols-4 gap-1">
                  {['left', 'right', 'top', 'bottom'].map(p => (
                    <button key={p} onClick={() => setColorBarPos(p as any)} className={`py-1 rounded text-[9px] font-bold border ${colorBarPos === p ? 'bg-emerald-500/10 border-emerald-500 text-emerald-400' : 'bg-neutral-800 border-transparent text-neutral-500'}`}>
                      {p.toUpperCase()}
                    </button>
                  ))}
                </div>
                <div className="grid grid-cols-3 gap-2">
                  <div className="space-y-1">
                    <label className="text-[8px] text-neutral-500 uppercase">Labels</label>
                    <input type="number" value={colorBarConfig.labels} onChange={(e) => setColorBarConfig({...colorBarConfig, labels: Number(e.target.value)})} className="w-full bg-neutral-800 border border-neutral-700 rounded px-1.5 py-0.5 text-[10px]" />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[8px] text-neutral-500 uppercase">Font Size</label>
                    <input type="number" value={colorBarConfig.fontSize} onChange={(e) => setColorBarConfig({...colorBarConfig, fontSize: Number(e.target.value)})} className="w-full bg-neutral-800 border border-neutral-700 rounded px-1.5 py-0.5 text-[10px]" />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[8px] text-neutral-500 uppercase">Decimals</label>
                    <input type="number" value={colorBarConfig.decimals} onChange={(e) => setColorBarConfig({...colorBarConfig, decimals: Number(e.target.value)})} className="w-full bg-neutral-800 border border-neutral-700 rounded px-1.5 py-0.5 text-[10px]" />
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Filters & Export */}
          <section className="bg-neutral-900 border border-neutral-800 rounded-xl p-3 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-emerald-400">
              <Sliders className="w-3.5 h-3.5" />
              <h2 className="text-[11px] font-bold uppercase tracking-wider">Filters & Export</h2>
            </div>
            
            <div className="grid grid-cols-3 gap-1">
              {(['none', 'gaussian', 'rof'] as const).map(t => (
                <button key={t} onClick={() => setDenoiseType(t)} className={`py-1 rounded text-[9px] font-bold border ${denoiseType === t ? 'bg-emerald-500/10 border-emerald-500 text-emerald-400' : 'bg-neutral-800 border-transparent text-neutral-500'}`}>
                  {t.toUpperCase()}
                </button>
              ))}
            </div>

            {denoiseType !== 'none' && (
              <div className="space-y-2 pt-1 animate-in fade-in slide-in-from-top-1">
                {denoiseType === 'gaussian' && (
                  <div className="space-y-1">
                    <div className="flex justify-between text-[9px] text-neutral-500 uppercase font-bold">
                      <span>Sigma</span>
                      <span className="text-emerald-400">{denoiseParams.sigma.toFixed(1)}</span>
                    </div>
                    <div className="flex gap-2">
                      <input type="range" min="0.1" max="10" step="0.1" value={denoiseParams.sigma} onChange={(e) => setDenoiseParams({ ...denoiseParams, sigma: Number(e.target.value) })} className="flex-1 h-1 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-emerald-500" />
                      <input type="number" value={denoiseParams.sigma} onChange={(e) => setDenoiseParams({ ...denoiseParams, sigma: Number(e.target.value) })} className="w-12 bg-neutral-800 border border-neutral-700 rounded px-1 text-right text-[10px] text-emerald-300" step="0.1" />
                    </div>
                  </div>
                )}
                {denoiseType === 'rof' && (
                  <div className="space-y-1">
                    <div className="flex justify-between text-[9px] text-neutral-500 uppercase font-bold">
                      <span>Lambda</span>
                      <span className="text-emerald-400">{denoiseParams.lambda.toFixed(2)}</span>
                    </div>
                    <div className="flex gap-2">
                      <input type="range" min="0.01" max="1" step="0.01" value={denoiseParams.lambda} onChange={(e) => setDenoiseParams({ ...denoiseParams, lambda: Number(e.target.value) })} className="flex-1 h-1 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-emerald-500" />
                      <input type="number" value={denoiseParams.lambda} onChange={(e) => setDenoiseParams({ ...denoiseParams, lambda: Number(e.target.value) })} className="w-12 bg-neutral-800 border border-neutral-700 rounded px-1 text-right text-[10px] text-emerald-300" step="0.01" />
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="space-y-2 pt-2 border-t border-neutral-800">
              <div className="grid grid-cols-4 gap-1">
                {['png', 'jpg', 'tif', 'svg'].map(f => (
                  <button key={f} onClick={() => setExportFormat(f as any)} className={`py-1 rounded text-[9px] font-bold border ${exportFormat === f ? 'bg-purple-500/10 border-purple-500 text-purple-400' : 'bg-neutral-800 border-transparent text-neutral-500'}`}>
                    {f.toUpperCase()}
                  </button>
                ))}
              </div>
              <input type="text" value={exportSlices} onChange={(e) => setExportSlices(e.target.value)} placeholder="current or 1-5, 10" className="w-full bg-neutral-800 border border-neutral-700 rounded px-2 py-1.5 text-[10px] text-neutral-300" />
              <button onClick={handleExport} disabled={!imageData || isProcessing} className="w-full bg-purple-600 hover:bg-purple-500 disabled:bg-neutral-800 py-1.5 rounded-lg text-xs font-bold flex items-center justify-center gap-2">
                {isProcessing ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />} Export
              </button>
            </div>
          </section>
        </div>

        {/* Main Viewer Area */}
        <div className="lg:col-span-8 space-y-6">
          <div className="bg-neutral-900 border border-neutral-800 rounded-3xl overflow-hidden shadow-2xl flex flex-col min-h-[700px] relative">
            {/* Viewer Header */}
            <div className="p-4 border-b border-neutral-800 flex items-center justify-between bg-neutral-900/80 backdrop-blur-sm z-10">
              <div className="flex items-center gap-4">
                <div className="flex items-center gap-2">
                  <Layers className="w-4 h-4 text-blue-400" />
                  <span className="text-sm font-medium">NeuroLens Viewer</span>
                </div>
                
                {/* View Mode Selector */}
                <div className="flex bg-neutral-800 p-0.5 rounded-lg border border-neutral-700">
                  {[
                    { id: 'axial', label: 'Normal', icon: Eye },
                    { id: 'sagittal', label: 'Left', icon: Maximize2 },
                    { id: 'coronal', label: 'Top', icon: Maximize2 },
                    { id: 'oblique', label: 'Oblique', icon: RefreshCw }
                  ].map(mode => (
                    <button
                      key={mode.id}
                      onClick={() => setViewMode(mode.id as any)}
                      className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[10px] font-bold transition-all ${viewMode === mode.id ? 'bg-blue-600 text-white shadow-lg' : 'text-neutral-500 hover:text-neutral-300'}`}
                    >
                      <mode.icon className="w-3 h-3" />
                      {mode.label.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-2 text-[10px] text-neutral-500">
                <Move className="w-3 h-3" /> <span>Drag to Pan • Scroll to Zoom</span>
              </div>
              {imageData && (
                <div className="bg-neutral-800 px-3 py-1 rounded-full border border-neutral-700 text-xs font-mono text-blue-400">
                  {currentSlice + 1} / {currentSliceDims.s}
                </div>
              )}
            </div>

            {/* Canvas Container */}
            <div onWheel={(e) => e.preventDefault()} onMouseDown={handleMouseDown} onMouseMove={handleMouseMove} onMouseUp={handleMouseUp} onMouseLeave={handleMouseUp} className="flex-1 relative flex items-center justify-center bg-neutral-950 overflow-hidden cursor-grab active:cursor-grabbing">
              {!imageData ? (
                <div className="text-center space-y-4">
                  <div className="w-20 h-20 bg-neutral-800 rounded-full flex items-center justify-center mx-auto border border-neutral-700 animate-pulse"><Upload className="w-8 h-8 text-neutral-600" /></div>
                  <h3 className="text-neutral-300 font-medium">NeuroLens MRI Processor</h3>
                  <p className="text-neutral-500 text-sm">Upload NIfTI or DICOM to begin</p>
                </div>
              ) : (
                <div className="relative transition-transform duration-75 ease-out" style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})`, transformOrigin: 'center' }}>
                  <canvas 
                    ref={canvasRef} 
                    className="shadow-2xl shadow-black/50 rounded-lg" 
                    style={{ 
                      imageRendering: 'pixelated',
                      aspectRatio: `${displayAspectRatio}`,
                      width: 'auto',
                      height: 'auto',
                      maxWidth: '100%',
                      maxHeight: '600px',
                      display: 'block'
                    }} 
                  />
                  {isProcessing && <div className="absolute inset-0 bg-neutral-950/60 backdrop-blur-sm flex items-center justify-center rounded-lg"><RefreshCw className="w-8 h-8 text-blue-500 animate-spin" /></div>}
                </div>
              )}

              {/* Color Bar Overlay */}
              {imageData && showColorBar && (
                <div className={`absolute p-2 bg-neutral-900/40 backdrop-blur-sm rounded-lg border border-neutral-800/50 ${
                  colorBarPos === 'right' ? 'right-4 top-1/2 -translate-y-1/2' :
                  colorBarPos === 'left' ? 'left-4 top-1/2 -translate-y-1/2' :
                  colorBarPos === 'top' ? 'top-20 left-1/2 -translate-x-1/2' :
                  'bottom-24 left-1/2 -translate-x-1/2'
                }`}>
                  <canvas ref={colorBarCanvasRef} />
                </div>
              )}
              
              {/* Zoom Indicator */}
              {imageData && <div className="absolute bottom-4 right-4 bg-neutral-900/80 border border-neutral-800 px-3 py-1 rounded-full text-[10px] font-mono text-neutral-400 flex items-center gap-2"><ZoomIn className="w-3 h-3" /> {Math.round(zoom * 100)}%</div>}
            </div>

            {/* Slice Slider */}
            {imageData && currentSliceDims.s > 1 && (
              <div className="p-4 border-t border-neutral-800 bg-neutral-900/50 z-10">
                <input type="range" min="0" max={currentSliceDims.s - 1} value={currentSlice} onChange={(e) => setCurrentSlice(Number(e.target.value))} className="w-full h-1.5 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-blue-500" />
              </div>
            )}
          </div>

          {/* Acquisition Parameters (Moved below viewer) */}
          <section className="bg-neutral-900 border border-neutral-800 rounded-xl p-4 shadow-sm">
            <div className="flex items-center gap-2 mb-3 text-blue-400">
              <Info className="w-4 h-4" />
              <h2 className="text-xs font-bold uppercase tracking-wider">Acquisition Parameters</h2>
            </div>
            {imageData ? (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-x-8 gap-y-2 text-[10px] font-mono">
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">Manufacturer</span>
                  <span className="text-right truncate max-w-[100px]">{imageData.metadata.manufacturer || 'N/A'}</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">TR / TE</span>
                  <span className="text-right">{imageData.metadata.tr || '?'}/{imageData.metadata.te || '?'} ms</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">Flip Angle</span>
                  <span className="text-right">{imageData.metadata.flipAngle || '?'}&deg;</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">FOV</span>
                  <span className="text-right">{imageData.metadata.fov || '?'} mm</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">Matrix Size</span>
                  <span className="text-right">{imageData.metadata.matrixSize?.join('x') || 'N/A'}</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">Resolution</span>
                  <span className="text-right">{imageData.metadata.resolution?.map(r => r.toFixed(2)).join('x') || 'N/A'} mm</span>
                </div>
                <div className="flex justify-between border-b border-neutral-800/50 pb-1">
                  <span className="text-neutral-500">NEX / Avg</span>
                  <span className="text-right">{imageData.metadata.nex || imageData.metadata.averages || '1'}</span>
                </div>
              </div>
            ) : (
              <p className="text-neutral-500 text-xs italic">No acquisition data found.</p>
            )}
          </section>
        </div>
      </main>

      <footer className="max-w-7xl mx-auto px-4 py-8 border-t border-neutral-900 mt-12">
        <p className="text-center text-neutral-600 text-[10px] font-mono uppercase tracking-widest">MRI Lens • Author: Hongyi Yang</p>
      </footer>
    </div>
  );
}
