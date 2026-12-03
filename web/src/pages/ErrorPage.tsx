import { Alert, Button, Group, Stack, Text, Title } from '@mantine/core';
import { IconAlertCircle, IconDownload } from '@tabler/icons-react';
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
    <Stack gap="xl">
      <Title order={1} className="page-title">Generation error</Title>
      <Alert
        color="red"
        icon={<IconAlertCircle size={18} />}
        title={error.title}
        role="alert"
      >
        <Text>{error.reason}</Text>
        <Text size="sm" mt="xs">{hints[error.kind]}</Text>
      </Alert>
      <Group gap="sm">
        <Button onClick={tryAgain}>Try again</Button>
        <Button variant="default" onClick={closeApp}>Close app</Button>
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
