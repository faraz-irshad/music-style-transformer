import { useEffect } from 'react';
import { Box, Container } from '@mantine/core';
import { Header } from './components';
import { ClosedPage, ErrorPage, JobStatusPage, ResultPage, UploadPage } from './pages';
import { useFlowStore } from './store';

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
    <Box className="app-shell">
      <Header />
      <Container size="md" py={{ base: 28, sm: 48 }}>
        <div className="page-container">
          <div key={phase} className="page-enter">
            {page}
          </div>
        </div>
      </Container>
    </Box>
  );
}
