import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';

export type Lang = 'zh' | 'en';

const STORAGE_KEY = 'hsim_ui_lang';

interface I18nContextValue {
  lang: Lang;
  isZh: boolean;
  setLang: (next: Lang) => void;
  toggleLang: () => void;
  /** Returns `zh` when language is Chinese, `en` when English. */
  t: (en: string, zh: string) => string;
}

const I18nContext = createContext<I18nContextValue>({
  lang: 'zh',
  isZh: true,
  setLang: () => {},
  toggleLang: () => {},
  t: (_en, zh) => zh,
});

function readInitialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // ignore storage errors in restricted iframes
  }
  return 'zh';
}

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<Lang>(readInitialLang);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const toggleLang = useCallback(() => {
    setLangState((prev) => {
      const next: Lang = prev === 'zh' ? 'en' : 'zh';
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    document.title =
      lang === 'zh' ? 'HeteroSim-GPU 仿真工作台' : 'HeteroSim-GPU Workbench';
  }, [lang]);

  const value = useMemo<I18nContextValue>(
    () => ({
      lang,
      isZh: lang === 'zh',
      setLang,
      toggleLang,
      t: (en: string, zh: string) => (lang === 'zh' ? zh : en),
    }),
    [lang, setLang, toggleLang]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
};

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}

/** Translate common fidelity preset labels while preserving technical clarity */
export function translatePresetLabel(presetId: string, fallback: string, lang: Lang): string {
  if (lang === 'en') return fallback;
  switch (presetId) {
    case 'full-cycle':
      return '全周期精确 (Full Cycle)';
    case 'deep-cycle':
      return '深度周期 (Deep Cycle)';
    case 'lockstep-layer':
      return '跨层锁步真实 .co';
    case 'hybrid-co':
      return '混合 .co + DES';
    case 'hybrid-co-fast-serving':
      return '混合 .co + 快速服务';
    case 'fast-des':
      return '快速算子 + DES';
    case 'full-fast':
      return '全快速解析 (Full Fast)';
    default:
      return fallback;
  }
}

/** Compact segmented language switcher for the workbench header */
export const LanguageToggle: React.FC = () => {
  const { lang, setLang } = useI18n();
  return (
    <div
      role="group"
      aria-label={lang === 'zh' ? '界面语言切换' : 'Interface language'}
      className="inline-flex items-center p-0.5 bg-slate-100 border border-slate-200 rounded-md shrink-0"
    >
      <button
        type="button"
        onClick={() => setLang('zh')}
        aria-pressed={lang === 'zh'}
        className={`h-7 px-2.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
          lang === 'zh'
            ? 'bg-white text-slate-900 shadow-xs'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        中文
      </button>
      <button
        type="button"
        onClick={() => setLang('en')}
        aria-pressed={lang === 'en'}
        className={`h-7 px-2.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
          lang === 'en'
            ? 'bg-white text-slate-900 shadow-xs'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        EN
      </button>
    </div>
  );
};
