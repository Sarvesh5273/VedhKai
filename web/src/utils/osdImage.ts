import type { OsdGroundTruthMask, ParsedOsdImage } from "../types";

export const OSD_CLASSES = [
  { id: 0, name: "Sea Surface", color: [0, 0, 0] as [number, number, number], hex: "#0f172a" },
  { id: 1, name: "Oil Spill", color: [0, 255, 255] as [number, number, number], hex: "#22d3ee" },
  { id: 2, name: "Look-alike", color: [255, 0, 0] as [number, number, number], hex: "#f43f5e" },
  { id: 3, name: "Ship", color: [153, 76, 0] as [number, number, number], hex: "#b45309" },
  { id: 4, name: "Land", color: [0, 153, 0] as [number, number, number], hex: "#10b981" },
] as const;

export function isOsdImageFileName(name: string): boolean {
  const lower = name.toLowerCase();
  return lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png");
}

function loadHtmlImage(file: File): Promise<{ img: HTMLImageElement; url: string }> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ img, url });
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Unable to decode image "${file.name}".`));
    };
    img.src = url;
  });
}

export async function parseOsdImageFile(file: File): Promise<ParsedOsdImage> {
  if (!isOsdImageFileName(file.name)) {
    throw new Error(
      `Unsupported file "${file.name}". OSD Image Mode accepts .jpg, .jpeg, or .png SAR images.`,
    );
  }
  const { img, url } = await loadHtmlImage(file);
  const width = img.naturalWidth;
  const height = img.naturalHeight;
  if (width <= 0 || height <= 0) {
    URL.revokeObjectURL(url);
    throw new Error("Image has zero dimensions.");
  }

  const maxDim = 640;
  const aspect = width / height;
  let previewW = width;
  let previewH = height;
  if (width > maxDim || height > maxDim) {
    if (width >= height) {
      previewW = maxDim;
      previewH = Math.max(1, Math.round(maxDim / aspect));
    } else {
      previewH = maxDim;
      previewW = Math.max(1, Math.round(maxDim * aspect));
    }
  }

  const canvas = document.createElement("canvas");
  canvas.width = previewW;
  canvas.height = previewH;
  const ctx = canvas.getContext("2d");
  let channelsIdentical = true;
  let meanUnit = 0.5;
  if (ctx) {
    ctx.drawImage(img, 0, 0, previewW, previewH);
    const data = ctx.getImageData(0, 0, previewW, previewH).data;
    let sum = 0;
    const count = previewW * previewH;
    for (let i = 0; i < data.length; i += 4) {
      if (Math.abs(data[i] - data[i + 1]) > 2 || Math.abs(data[i + 1] - data[i + 2]) > 2) {
        channelsIdentical = false;
      }
      sum += (data[i] + data[i + 1] + data[i + 2]) / (3 * 255);
    }
    meanUnit = count > 0 ? sum / count : 0.5;
  }

  return {
    fileName: file.name,
    fileSizeBytes: file.size,
    width,
    height,
    previewWidth: previewW,
    previewHeight: previewH,
    channelsIdentical,
    meanUnit,
    previewUrl: url,
    fileObject: file,
  };
}

export async function parseOsdGroundTruthPng(
  file: File,
  expectedWidth: number,
  expectedHeight: number,
): Promise<OsdGroundTruthMask> {
  if (!file.name.toLowerCase().endsWith(".png")) {
    throw new Error("OSD 1-D ground-truth mask must be a .png file (from labels_1D/).");
  }
  const { img, url } = await loadHtmlImage(file);
  try {
    if (img.naturalWidth !== expectedWidth || img.naturalHeight !== expectedHeight) {
      throw new Error(
        `Shape mismatch: SAR image is ${expectedWidth}×${expectedHeight}, mask is ${img.naturalWidth}×${img.naturalHeight}.`,
      );
    }
    return {
      fileName: file.name,
      width: img.naturalWidth,
      height: img.naturalHeight,
      fileObject: file,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}
