import { useEffect, useState } from "react";

export type Locale = "zh-CN" | "en";

const STORAGE_KEY = "erasso.lang";

export interface Copy {
  brand: string;
  tagline: string;
  language: string;
  uploadTitle: string;
  uploadHint: string;
  pick: string;
  start: string;
  working: string;
  clearList: string;
  imagesTitle: string;
  emptyList: string;
  previewTitle: string;
  previewEmpty: string;
  before: string;
  after: string;
  splitX: string;
  splitY: string;
  download: string;
  downloadZip: string;
  downloadAll: string;
  exportTitle: string;
  keepOriginal: string;
  exportHint: string;
  removeItem: string;
  stateReady: string;
  stateUploading: string;
  stateWorking: string;
  stateDone: string;
  stateClean: string;
  stateFailed: string;
  targetsCleaned: (count: number) => string;
  requestFailed: string;
}

const en: Copy = {
  brand: "Erasso",
  tagline: "Local AI image watermark cleaner",
  language: "Switch language",
  uploadTitle: "Drop images here or tap to pick files",
  uploadHint: "PNG, JPEG or WebP. Everything runs on this device.",
  pick: "Choose files",
  start: "Start cleaning",
  working: "Working…",
  clearList: "Clear list",
  imagesTitle: "Images",
  emptyList: "Nothing added yet",
  previewTitle: "Preview",
  previewEmpty: "Add an image to see the result here",
  before: "Before",
  after: "After",
  splitX: "Left-right split",
  splitY: "Top-bottom split",
  download: "Download",
  downloadZip: "Download ZIP",
  downloadAll: "Download all",
  exportTitle: "Export sizes",
  keepOriginal: "Keep original size",
  exportHint: "Scaled proportionally to fit inside the chosen box.",
  removeItem: "Remove",
  stateReady: "Queued",
  stateUploading: "Uploading",
  stateWorking: "Cleaning",
  stateDone: "Done",
  stateClean: "No watermark found",
  stateFailed: "Failed",
  targetsCleaned: (count) => `${count} target${count === 1 ? "" : "s"} cleaned`,
  requestFailed: "Request failed. Please try again.",
};

const zh: Copy = {
  brand: "Erasso",
  tagline: "本地 AI 图片水印清除",
  language: "切换语言",
  uploadTitle: "拖入图片，或点按选择文件",
  uploadHint: "支持 PNG、JPEG、WebP，全部在本机处理。",
  pick: "选择文件",
  start: "开始清除",
  working: "处理中…",
  clearList: "清空列表",
  imagesTitle: "图片列表",
  emptyList: "还没有添加图片",
  previewTitle: "效果查看",
  previewEmpty: "添加图片后会在这里显示效果",
  before: "去除前",
  after: "去除后",
  splitX: "左右分割",
  splitY: "上下分割",
  download: "下载",
  downloadZip: "下载压缩包",
  downloadAll: "下载全部结果",
  exportTitle: "导出规格",
  keepOriginal: "保持原始尺寸",
  exportHint: "等比缩放并完整放入所选尺寸框。",
  removeItem: "移除",
  stateReady: "等待处理",
  stateUploading: "上传中",
  stateWorking: "正在清除",
  stateDone: "已完成",
  stateClean: "未检测到水印",
  stateFailed: "处理失败",
  targetsCleaned: (count) => `已清除 ${count} 处`,
  requestFailed: "请求失败，请重试。",
};

const translations: Record<Locale, Copy> = { en, "zh-CN": zh };

function detectLocale(): Locale {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "en" || stored === "zh-CN") return stored;
  } catch {
    // storage may be unavailable
  }
  return navigator.language.toLowerCase().startsWith("zh") ? "zh-CN" : "en";
}

export function useLocale() {
  const [locale, setLocale] = useState<Locale>(detectLocale);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, locale);
    } catch {
      // storage may be unavailable
    }
    document.documentElement.lang = locale;
  }, [locale]);

  return { locale, setLocale, copy: translations[locale] };
}
