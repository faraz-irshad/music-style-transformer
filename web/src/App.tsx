import { Box, Container, MantineProvider, Tabs } from '@mantine/core';
import { Header } from './components/Header';
import { GenerationPage } from './pages/GenerationPage';
import { PrecomputedExamplePage } from './pages/PrecomputedExamplePage';
import { theme } from './styles/theme';
import '@mantine/core/styles.css';

export function App() {
  return (
    <MantineProvider theme={theme} defaultColorScheme="light">
      <Box className="app-shell">
        <Header />
        <Container size="md" py={{ base: 28, sm: 48 }}>
          <Tabs defaultValue="generate">
            <Tabs.List mb="xl" aria-label="Accompaniment pages">
              <Tabs.Tab value="generate">Generate accompaniment</Tabs.Tab>
              <Tabs.Tab value="examples">Precomputed examples</Tabs.Tab>
            </Tabs.List>
            <Tabs.Panel value="generate">
              <GenerationPage />
            </Tabs.Panel>
            <Tabs.Panel value="examples">
              <PrecomputedExamplePage />
            </Tabs.Panel>
          </Tabs>
        </Container>
      </Box>
    </MantineProvider>
  );
}
