import React from 'react';
import { createRoot } from 'react-dom/client';
import { PALETTE_CSS } from '../../preview/index.js';
import { App } from './App';
import './style.css';

// style.css takes every color from the palette's properties.
const palette = document.createElement('style');
palette.textContent = PALETTE_CSS;
document.head.prepend(palette);

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><App /></React.StrictMode>,
);
