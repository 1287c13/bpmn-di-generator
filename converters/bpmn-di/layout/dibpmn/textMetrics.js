// Метрики текста: `wrap_words`, `plate_size`, `text_lines` исходника.

import {
  CHAR_W, LABEL_CHAR_W, LABEL_LINE_H, LABEL_MAX_W,
} from './constants.js';

/** Разбить слова на строки не длиннее `cap` символов (слово не рвётся). */
export function wrapWords(words, cap) {
  const lines = [];
  let cur = '';
  for (const word of words) {
    const trial = (cur + ' ' + word).trim();
    if (cur && trial.length > cap) {
      lines.push(cur);
      cur = word;
    } else {
      cur = trial;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

/**
 * Размер плашки подписи: `{ w, h, lines }`.
 *
 * Ширина ограничена `LABEL_MAX_W`: слова набиваются в строку жадно; слово не
 * разрывается (слово длиннее константы занимает строку целиком). Перенос — по
 * метрике внешней подписи (render 11px: `LABEL_CHAR_W`, cap =
 * int(90 / 5.83) = 15), высота строки — `LABEL_LINE_H`; `w` — ширина самой
 * длинной строки по `CHAR_W` (у подписи 11px это запас на широкие буквы —
 * нарисованный текст не вылезает за плашку), `h` — число строк · `LABEL_LINE_H`.
 */
export function plateSize(text) {
  const words = String(text === null || text === undefined ? '' : text)
    .split(/\s+/).filter(Boolean);
  if (!words.length) return { w: 0.0, h: 0.0, lines: [] };
  const cap = Math.trunc(LABEL_MAX_W / LABEL_CHAR_W);
  const lines = wrapWords(words, cap);
  let longest = 0;
  for (const line of lines) longest = Math.max(longest, line.length);
  return { w: longest * CHAR_W, h: lines.length * LABEL_LINE_H, lines };
}

/**
 * Строки текста, свёрнутые по ширине `maxW` (перенос по словам).
 * Слово не рвётся; `cap` — сколько символов влезает в `maxW` по общей
 * метрике текста (`CHAR_W`).
 */
export function textLines(text, maxW) {
  const words = String(text === null || text === undefined ? '' : text)
    .split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const cap = Math.max(1, Math.trunc(maxW / CHAR_W));
  return wrapWords(words, cap);
}
