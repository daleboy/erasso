import { useEffect, useState } from "react";

export type Locale = "zh-CN" | "en";

const STORAGE_KEY = "erasso.locale";

export interface Copy {
  brand: string;
  tagline: string;
  language: string;
  dropTitle: string;
  dropHint: string;
  process: string;
  processing: string;
  clear: string;
  queue: string;
  empty: string;
  preview: string;
  original: string;
  cleaned: string;
  leftRight: string;
  topBottom: string;
  download: string;
  downloadZip: string;
  downloadAll: string;
  downloadSize: string;
  sizeOriginal: string;
  sizeHint: string;
  remove: string;
  statusReady: string;
  statusUploading: string;
  statusProcessing: string;
  statusCleaned: string;
  statusNoWatermark: string;
  statusError: string;
  marksFound: (count: number) => string;
  failed: string;
}

const en: Copy = {
  brand: "Erasso",
  tagline: "Local AI image watermark remover",
  language: "Language",
  dropTitle: "Drop images here or click to choose",
  dropHint: "PNG, JPEG, WebP. Images stay on this machine.",
  process: "Remove watermarks",
  processing: "Processing…",
  clear: "Clear",
  queue: "Queue",
  empty: "No images yet",
  preview: "Preview",
  original: "Original",
  cleaned: "Cleaned",
  leftRight: "Compare left and right",
  topBottom: "Compare top and bottom",
  download: "Download",
  downloadZip: "Download ZIP",
  downloadAll: "Download all",
  downloadSize: "Download size",
  sizeOriginal: "Original",
  sizeHint: "Scaled to fit the selected size; aspect ratio preserved.",
  remove: "Remove",
  statusReady: "Ready",
  statusUploading: "Uploading",
  statusProcessing: "Processing",
  statusCleaned: "Watermarks removed",
  statusNoWatermark: "No watermark found",
  statusError: "Failed",
  marksFound: (count) => `${count} watermark target${count === 1 ? "" : "s"}`,
  failed: "Request failed",
};

const zh: Copy = {
  brand: "Erasso",
  tagline: "本地 AI 图片去水印",
  language: "语言",
  dropTitle: "拖入图片，或点击选择文件",
  dropHint: "支持 PNG、JPEG、WebP，图片只在本机处理。",
  process: "开始去除水印",
  processing: "处理中…",
  clear: "清空",
  queue: "队列",
  empty: "还没有图片",
  preview: "效果预览",
  original: "原图",
  cleaned: "处理后",
  leftRight: "左右对比",
  topBottom: "上下对比",
  download: "下载",
  downloadZip: "打包下载",
  downloadAll: "下载全部",
  downloadSize: "下载尺寸",
  sizeOriginal: "原尺寸",
  sizeHint: "按比例缩放，完整装入所选尺寸。",
  remove: "移除",
  statusReady: "待处理",
  statusUploading: "上传中",
  statusProcessing: "处理中",
  statusCleaned: "水印已去除",
  statusNoWatermark: "未发现水印",
  statusError: "处理失败",
  marksFound: (count) => `${count} 处清除目标`,
  failed: "请求失败",
};

const translations: Record<Locale, Copy> = { en, "zh-CN": zh };

function detectLocale(): Locale {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "en" || stored === "zh-CN") return stored;
  } catch {
    // ignore storage errors
  }
  return navigator.language.toLowerCase().startsWith("zh") ? "zh-CN" : "en";
}

export function useLocale() {
  const [locale, setLocale] = useState<Locale>(detectLocale);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, locale);
    } catch {
      // ignore storage errors
    }
    document.documentElement.lang = locale;
  }, [locale]);

  return { locale, setLocale, copy: translations[locale] };
}
