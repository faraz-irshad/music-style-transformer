import { Box, Button, Group, Paper, Stack, Text, Title } from '@mantine/core';
import { IconAlertCircle, IconDownload, IconX } from '@tabler/icons-react';
import { useFlowStore } from '../store/flow';

const hints = {
  invalid_file: 'Choose a supported MIDI file and try again.',
  submission_rejected: 'Check the service and try submitting again.',
  job_failed: 'You can submit the melody again to start a new job.',
  no_accompaniment: 'Try another melody or style.',
  render_failed: 'The MIDI output is available even though audio could not be rendered.',
  connection: 'Check that the local generation service is running.',
} as const;

export function ErrorPage() {
  const error = useFlowStore((state) => state.error);
  const tryAgain = useFlowStore((state) => state.tryAgain);
  const closeApp = useFlowStore((state) => state.closeApp);
  if (!error) return null;

  return (
    <Stack gap="xl" className="stagger">
      <Paper className="error-card" p={{ base: 'lg', sm: 'xl' }} role="alert">
        <span className="error-icon" aria-hidden="true"><IconAlertCircle size={28} /></span>
        <Box>
          <Text className="eyebrow">LET’S TRY THAT AGAIN</Text>
          <Title order={1} mt="xs" className="page-title">{error.title}</Title>
          <Text mt="sm">{error.reason}</Text>
          <Text size="sm" c="dimmed" mt="sm">{hints[error.kind]}</Text>
        </Box>
      </Paper>
      <Group gap="sm">
        <Button onClick={tryAgain}>Try again</Button>
        <Button variant="subtle" color="gray" onClick={closeApp} leftSection={<IconX size={17} />}>
          Close app
        </Button>
        {error.midiUrl && (
          <Button
            component="a"
            href={error.midiUrl}
            download
            variant="light"
            leftSection={<IconDownload size={17} />}
          >
            Download MIDI anyway
          </Button>
        )}
      </Group>
    </Stack>
  );
}
