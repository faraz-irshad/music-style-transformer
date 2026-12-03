import { Stack, Text, Title } from '@mantine/core';
import { IconCheck } from '@tabler/icons-react';

export function ClosedPage() {
  return (
    <Stack align="center" justify="center" mih="50vh" className="closed-page">
      <span className="closed-mark" aria-hidden="true"><IconCheck size={30} stroke={2.5} /></span>
      <Title order={1} className="page-title">Session ended</Title>
      <Text c="dimmed">You can close this tab.</Text>
    </Stack>
  );
}
