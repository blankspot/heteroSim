import React from 'react';
import { HelpCircle } from 'lucide-react';

interface ParamHelpProps {
  tip: string;
}

/**
 * Compact "?" icon placed inline next to a simulation parameter label.
 * Reveals a concise Chinese/technical explanation on mouse hover or keyboard focus.
 */
export const ParamHelp: React.FC<ParamHelpProps> = ({ tip }) => (
  <span className="relative inline-flex items-center ml-1 align-middle group/tip">
    <button
      type="button"
      tabIndex={0}
      aria-label={tip}
      onClick={(e) => e.preventDefault()}
      className="inline-flex items-center justify-center text-slate-400 hover:text-slate-700 focus:text-slate-800 focus:outline-none cursor-help"
    >
      <HelpCircle className="w-3.5 h-3.5" />
    </button>
    <span
      role="tooltip"
      className="pointer-events-none opacity-0 group-hover/tip:opacity-100 group-focus-within/tip:opacity-100 transition-opacity duration-150 absolute left-1/2 -translate-x-1/2 bottom-full mb-1.5 z-50 w-56 px-2.5 py-1.5 rounded-md bg-slate-900 text-white text-[11px] font-normal font-sans leading-snug shadow-lg text-left whitespace-normal"
    >
      {tip}
    </span>
  </span>
);
