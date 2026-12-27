import PALETTE from './palette.json' with { type: 'json' };

/** PESLite's colors, defined only in palette.json beside this file: a light and a dark theme. */


type Theme = typeof PALETTE.light;

/** A palette value in CSS: a color, or the property of the color it names. */
const css = (value: string) => value.startsWith('#') ? value : `var(--pes-${value})`;

function properties(theme: Theme): string {
  return Object.entries(theme).map(([name, value]) => `--pes-${name}:${css(value)};`).join('');
}

/**
 * Stylesheet that defines the palette's properties: the light theme, or the dark one when the
 * system asks for it or VS Code shows a dark theme (VS Code marks its webview's body).
 */
export const PALETTE_CSS = [
  `:root,.vscode-light,.vscode-high-contrast-light{color-scheme:light;${properties(PALETTE.light)}}`,
  `@media (prefers-color-scheme:dark){:root{color-scheme:dark;${properties(PALETTE.dark)}}}`,
  `.vscode-dark,.vscode-high-contrast:not(.vscode-high-contrast-light){color-scheme:dark;${properties(PALETTE.dark)}}`,
].join('\n');

/** Calls back whenever the theme in use may have changed, for drawings that read the palette. */
export function onThemeChange(callback: () => void): () => void {
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  const observer = new MutationObserver(callback);
  media.addEventListener('change', callback);
  observer.observe(document.body, { attributes: true, attributeFilter: ['class'] });
  return () => { media.removeEventListener('change', callback); observer.disconnect(); };
}
