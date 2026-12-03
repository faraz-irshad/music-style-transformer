import { useEffect } from 'react';
import { Box, Container, MantineProvider } from '@mantine/core';
import { Header } from './components/Header';
import { ClosedPage } from './pages/ClosedPage';
import { ErrorPage } from './pages/ErrorPage';
import { JobStatusPage } from './pages/JobStatusPage';
import { ResultPage } from './pages/ResultPage';
import { UploadPage } from './pages/UploadPage';
import { useFlowStore } from './store/flow';
import { theme } from './styles/theme';
import '@mantine/core/styles.css';

export function App() {
  const phase = useFlowStore((state) => state.phase);
  const checkService = useFlowStore((state) => state.checkService);

  useEffect(() => {
    void checkService();
  }, [checkService]);

  const page = {
    upload: <UploadPage />,
    status: <JobStatusPage />,
    result: <ResultPage />,
    error: <ErrorPage />,
    closed: <ClosedPage />,
  }[phase];

  return (
    <MantineProvider theme={theme} defaultColorScheme="light">
      <Box className="app-shell">
        <Header />
        <Container size="md" py={{ base: 28, sm: 48 }}>
          {page}
        </Container>
      </Box>
    </MantineProvider>
  );
}
