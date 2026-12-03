import {
  ActionIcon,
  Badge,
  Box,
  Container,
  Group,
  Text,
  Tooltip,
  useComputedColorScheme,
  useMantineColorScheme,
} from '@mantine/core';
import { IconMoon, IconMusic, IconSun } from '@tabler/icons-react';
import { useFlowStore } from '../store/flow';

export function Header() {
  const { setColorScheme } = useMantineColorScheme();
  const computedColorScheme = useComputedColorScheme('light', { getInitialValueInEffect: true });
  const mode = useFlowStore((state) => state.health.mode);
  const dark = computedColorScheme === 'dark';

  return (
    <Box className="site-header">
      <Container size="md" py="md">
        <Group justify="space-between" gap="md" wrap="nowrap" className="header-layout">
          <Group gap="sm" wrap="nowrap" className="header-brand">
            <span className="brand-mark" aria-hidden="true">
              <IconMusic size={21} stroke={2.2} />
            </span>
            <Box>
              <Text fw={750} size="sm" className="brand-name">
                Piano Accompaniment
              </Text>
              <Text size="xs" c="dimmed" mt={2}>
                ELTE Budapest · BSc thesis
              </Text>
            </Box>
          </Group>
          <Group gap="sm" wrap="nowrap" className="header-tools">
            <Badge className="mode-badge" variant="light" color="violet">
              {mode === 'demo' ? 'Demo · replaying saved results' : 'Live local inference'}
            </Badge>
            <Tooltip label={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
              <ActionIcon
                variant="subtle"
                color="violet"
                size="lg"
                radius="xl"
                aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
                onClick={() => setColorScheme(dark ? 'light' : 'dark')}
              >
                {dark ? <IconSun size={19} /> : <IconMoon size={19} />}
              </ActionIcon>
            </Tooltip>
          </Group>
        </Group>
      </Container>
    </Box>
  );
}
