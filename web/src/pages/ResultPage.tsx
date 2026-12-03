import { useEffect, useRef } from 'react';
import {
  Alert,
  Anchor,
  Box,
  Button,
  Group,
  Loader,
  Paper,
  SimpleGrid,
  Stack,
  Text,
  Title,
} from '@mantine/core';
import { IconAlertCircle, IconDownload } from '@tabler/icons-react';
import { useFlowStore } from '../store/flow';

const noteCount = (value: number | null) => value ?? '—';

export function ResultPage() {
  const job = useFlowStore((state) => state.job);
  const preview = useFlowStore((state) => state.preview);
  const newMelody = useFlowStore((state) => state.newMelody);
  const closeApp = useFlowStore((state) => state.closeApp);
  const inputAudioRef = useRef<HTMLAudioElement>(null);
  const outputAudioRef = useRef<HTMLAudioElement>(null);

  useEffect(() => () => {
    for (const player of [inputAudioRef.current, outputAudioRef.current]) {
      if (!player) continue;
      player.pause();
      player.currentTime = 0;
    }
  }, []);

  if (!job) return null;

  const onAudioPlay = (player: HTMLAudioElement | null) => {
    if (!player) return;
    const otherPlayer = player === inputAudioRef.current
      ? outputAudioRef.current
      : inputAudioRef.current;
    otherPlayer?.pause();
  };
  const inputReady = preview?.status === 'ready' && preview.wav_url;
  const previewPending = preview?.status === 'queued' || preview?.status === 'rendering';
  const styleName = job.style === 'baroque' ? 'Baroque' : 'Romantic';

  return (
    <Stack gap="xl">
      <Box>
        <Text className="eyebrow">OUTPUT</Text>
        <Title order={1} mt={8} className="page-title">Generated result</Title>
      </Box>

      <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
        <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
          <Stack gap="md">
            <Title order={2} size="h3">Input melody</Title>
            {inputReady ? (
              <audio
                ref={inputAudioRef}
                className="audio-control"
                controls
                preload="metadata"
                src={preview.wav_url}
                onPlay={(event) => onAudioPlay(event.currentTarget)}
                aria-label={`Input melody: ${job.filename}`}
              >
                Your browser does not support audio playback.
              </audio>
            ) : previewPending ? (
              <Group gap="xs" role="status" aria-live="polite">
                <Loader size="xs" />
                <Text size="sm" c="dimmed">Rendering input melody preview…</Text>
              </Group>
            ) : (
              <Text size="sm" c="dimmed">Input audio unavailable</Text>
            )}
          </Stack>
        </Paper>

        <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
          <Stack gap="md">
            <Title order={2} size="h3">AI {styleName} accompaniment</Title>
            <audio
              ref={outputAudioRef}
              className="audio-control"
              controls
              preload="metadata"
              src={job.wav_url}
              onPlay={(event) => onAudioPlay(event.currentTarget)}
              aria-label={`AI ${styleName} output audio for ${job.filename}`}
            >
              Your browser does not support audio playback.
            </audio>
          </Stack>
        </Paper>
      </SimpleGrid>

      <Paper className="result-summary" p="md" radius="md">
        <Stack gap="xs">
          <Title order={2} size="h3">Validation</Title>
          <Text size="sm">
            Melody kept: {noteCount(job.melody_notes_matched)} of {job.input_note_count} notes
          </Text>
          <Text size="sm">
            Accompaniment added: {noteCount(job.accompaniment_notes)} notes
          </Text>
          <Text size="sm">
            Total output notes: {noteCount(job.total_output_notes)}
          </Text>
          {job.melody_notes_matched != null
            && job.melody_notes_matched < job.input_note_count && (
              <Alert
                color="orange"
                icon={<IconAlertCircle size={18} />}
                role="status"
              >
                Some melody notes were not matched in the output.
              </Alert>
            )}
        </Stack>
      </Paper>

      <Group gap="sm" wrap="wrap">
        <Button
          component="a"
          href={job.midi_url}
          download
          variant="light"
          leftSection={<IconDownload size={17} />}
        >
          Download MIDI
        </Button>
        <Anchor
          href={job.wav_url}
          download
          size="sm"
          className="mantine-Button-root"
          aria-label="Download WAV"
        >
          <Button
            component="span"
            variant="light"
            leftSection={<IconDownload size={17} />}
          >
            Download WAV
          </Button>
        </Anchor>
        <Button variant="default" onClick={newMelody}>New melody</Button>
        <Button variant="default" onClick={closeApp}>Close app</Button>
      </Group>
    </Stack>
  );
}
