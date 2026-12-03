import {
  Alert,
  Box,
  Button,
  FileInput,
  Group,
  Paper,
  SegmentedControl,
  Stack,
  Text,
  Title,
} from '@mantine/core';
import { IconAlertCircle, IconMusic, IconPlayerPlay, IconUpload } from '@tabler/icons-react';
import { useFlowStore } from '../store/flow';

const formatSize = (bytes: number) =>
  bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;

export function UploadPage() {
  const file = useFlowStore((state) => state.file);
  const style = useFlowStore((state) => state.style);
  const submitting = useFlowStore((state) => state.submitting);
  const health = useFlowStore((state) => state.health);
  const setFile = useFlowStore((state) => state.setFile);
  const setStyle = useFlowStore((state) => state.setStyle);
  const generate = useFlowStore((state) => state.generate);
  const demoUnavailable = health.mode === 'demo' && health.demoReady === false;

  return (
    <Stack gap="xl">
      <Box>
        <Text className="eyebrow">LOCAL INFERENCE · CPU</Text>
        <Title order={1} mt={8} className="page-title">
          Create a piano accompaniment
        </Title>
        <Text c="dimmed" mt="sm" maw={680}>
          Keep your melody, choose a trained style adapter, and generate a
          new piano arrangement locally. CPU generation can take a few
          minutes; this page stays available while it runs.
        </Text>
      </Box>

      {health.available === false && (
        <Alert
          color="orange"
          icon={<IconAlertCircle size={18} />}
          title="Local generation service is disconnected"
          role="status"
        >
          Start the backend in Terminal 1, then reload this page.
        </Alert>
      )}
      {demoUnavailable && (
        <Alert
          color="orange"
          icon={<IconAlertCircle size={18} />}
          title="Demo generation is not ready"
          role="status"
        >
          The demo service is not ready to accept generation requests.
        </Alert>
      )}

      <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
        <Stack gap="xl">
          <section aria-labelledby="input-heading">
            <Group gap="sm" mb="md">
              <span className="step-number">1</span>
              <Box>
                <Title id="input-heading" order={2} size="h3">Input melody</Title>
                <Text size="sm" c="dimmed">Upload a single melody as a MIDI file.</Text>
              </Box>
            </Group>
            <FileInput
              label="Melody MIDI file"
              description="Accepted: .mid or .midi · Up to 20 MiB · Up to 90 seconds"
              placeholder="Choose a MIDI file"
              accept=".mid,.midi,audio/midi,audio/x-midi"
              value={file}
              onChange={setFile}
              clearable
              leftSection={<IconUpload size={17} />}
              aria-label="Upload melody MIDI file"
              disabled={submitting}
            />
            {file && (
              <Paper className="file-summary" mt="md" p="sm" radius="md">
                <Group justify="space-between" wrap="wrap" gap="xs">
                  <Group gap="xs" wrap="nowrap">
                    <IconMusic size={18} aria-hidden="true" />
                    <Text size="sm" fw={600} style={{ overflowWrap: 'anywhere' }}>
                      {file.name}
                    </Text>
                  </Group>
                  <Text size="xs" c="dimmed">{formatSize(file.size)}</Text>
                </Group>
              </Paper>
            )}
          </section>

          <section aria-labelledby="style-heading">
            <Group gap="sm" mb="md">
              <span className="step-number">2</span>
              <Box>
                <Title id="style-heading" order={2} size="h3">Choose a style</Title>
                <Text size="sm" c="dimmed">
                  Each option loads its matching trained LoRA adapter.
                </Text>
              </Box>
            </Group>
            <SegmentedControl
              fullWidth
              value={style}
              onChange={(value) => setStyle(value as 'baroque' | 'romantic')}
              data={[
                { label: 'Baroque', value: 'baroque' },
                { label: 'Romantic', value: 'romantic' },
              ]}
              aria-label="Choose accompaniment style"
              disabled={submitting}
              className="style-selector"
            />
          </section>

          <Group justify="space-between" align="center" wrap="wrap" gap="md">
            <Text size="sm" c="dimmed" maw={390}>
              Previewing and changing style do not run the model. Generation
              starts only when you choose Generate.
            </Text>
            <Button
              size="md"
              leftSection={<IconPlayerPlay size={18} />}
              onClick={() => void generate()}
              disabled={
                !file
                || submitting
                || health.available === false
                || demoUnavailable
              }
              loading={submitting}
              aria-label="Generate piano accompaniment"
            >
              Generate accompaniment
            </Button>
          </Group>
        </Stack>
      </Paper>

      <Text size="xs" c="dimmed" ta="center">
        Live local inference · The melody is held fixed; this is accompaniment
        generation, not full style transfer.
      </Text>
    </Stack>
  );
}
