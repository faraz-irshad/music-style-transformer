import { Group, Box, Text, Container } from '@mantine/core';

export function Header() {
  return (
    <Box className="site-header">
      <Container size="md" py="md">
        <Group justify="space-between" gap="md" wrap="wrap">
          <Box>
            <Text fw={700} size="sm" c="violet.8">
              ELTE Budapest · BSc thesis
            </Text>
            <Text fw={600} size="sm" mt={2}>
              Style-conditioned piano accompaniment
            </Text>
          </Box>
          <Text size="xs" c="dimmed" ta="right">
            Fixed melody in · Baroque or Romantic out
          </Text>
        </Group>
      </Container>
    </Box>
  );
}
