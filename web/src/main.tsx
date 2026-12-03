import React from 'react';
import ReactDOM from 'react-dom/client';
import { MantineProvider, type MantineThemeOverride } from '@mantine/core';
import '@mantine/core/styles.css';
import '@fontsource-variable/inter';
import { App } from './App';
import './styles.css';

const theme: MantineThemeOverride = {
  fontFamily: '"Inter Variable", Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
  headings: {
    fontFamily: '"Inter Variable", Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    fontWeight: '700',
  },
  primaryColor: 'violet',
  defaultRadius: 'lg',
  components: {
    Button: {
      defaultProps: {
        radius: 'xl',
        color: 'violet',
      },
    },
    Paper: {
      defaultProps: {
        radius: 'lg',
      },
    },
  },
};

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <MantineProvider theme={theme} defaultColorScheme="auto">
      <App />
    </MantineProvider>
  </React.StrictMode>
);
