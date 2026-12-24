import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';

const localShadow = location.hostname === '127.0.0.1' && location.port === '8771';
const App = React.lazy<React.ComponentType>(() => localShadow
  ? import('./pages/ShadowPage')
  : import('./App').then(({App}) => ({default: App})));

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <React.Suspense fallback={null}><App /></React.Suspense>
  </React.StrictMode>,
);
