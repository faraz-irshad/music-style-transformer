import { useEffect, useRef, useState } from 'react';
import {
  Alert,
  Anchor,
  Badge,
  Box,
  Button,
  Container,
  FileInput,
  Group,
  Loader,
  Paper,
  SegmentedControl,
  Stack,
  Text,
  Title,
} from '@mantine/core';
import {
  IconAlertCircle,
  IconCheck,
  IconDownload,
  IconMusic,
  IconPlayerPlay,
  IconUpload,
} from '@tabler/icons-react';
import { Header } from './Header';
import {
  checkInferenceService,
  getGenerationJob,
  getInputPreview,
  ServiceRequestError,
  submitGeneration,
  submitInputPreview,
  type GenerationJob,
  type InputPreview,
} from '../services/api';

type Style = 'baroque' | 'romantic';
type RequestError = {
  message: string;
  kind: 'validation' | 'request' | 'connection';
};

const isJobActive = (status: GenerationJob['status']) =>
  status === 'queued' || status === 'generating' || status === 'rendering';

const jobStatusLabel: Record<GenerationJob['status'], string> = {
  queued: 'Queued',
  generating: 'Generating',
  rendering: 'Rendering output audio',
  completed: 'Completed',
  failed: 'Failed',
};

const formatDuration = (seconds: number) => `${seconds.toFixed(1)} seconds`;

const formatSize = (bytes: number) =>
  bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;

function playerError(error: unknown, fallback: string): RequestError {
  if (error instanceof ServiceRequestError && error.status === 404) {
    return { message: error.message, kind: 'connection' };
  }
  if (error instanceof ServiceRequestError && [400, 413].includes(error.status)) {
    return { message: error.message, kind: 'validation' };
  }
  return {
    message: error instanceof Error ? error.message : fallback,
    kind: 'request',
  };
}

export function Workspace() {
  const [file, setFile] = useState<File | null>(null);
  const [style, setStyle] = useState<Style>('baroque');
  const [preview, setPreview] = useState<InputPreview | null>(null);
  const [previewSubmitting, setPreviewSubmitting] = useState(false);
  const [previewError, setPreviewError] = useState<RequestError | null>(null);
  const [job, setJob] = useState<GenerationJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [serviceAvailable, setServiceAvailable] = useState<boolean | null>(null);
  const [requestError, setRequestError] = useState<RequestError | null>(null);
  const inputAudioRef = useRef<HTMLAudioElement>(null);
  const outputAudioRef = useRef<HTMLAudioElement>(null);
  const activeAudioRef = useRef<HTMLAudioElement | null>(null);
  const previewRequestId = useRef(0);
  const busy = submitting || (job !== null && isJobActive(job.status));

  useEffect(() => {
    let active = true;
    checkInferenceService()
      .then(() => active && setServiceAvailable(true))
      .catch(() => active && setServiceAvailable(false));
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!preview || preview.status === 'ready' || preview.status === 'failed') return;
    let active = true;
    let timeout: ReturnType<typeof setTimeout>;

    const refresh = async () => {
      try {
        const latest = await getInputPreview(preview.id);
        if (active) {
          setPreview(latest);
          setPreviewError(null);
          if (latest.status === 'failed') {
            setPreviewError({
              message: latest.error ?? 'Input melody audio rendering failed.',
              kind: 'request',
            });
          }
        }
      } catch (error) {
        if (active) {
          if (error instanceof ServiceRequestError && error.status === 404) {
            setPreview({
              ...preview,
              status: 'failed',
              error: 'The preview service restarted and no longer has this preview.',
            });
          }
          setPreviewError(playerError(error, 'Could not load the input audio preview.'));
        }
      } finally {
        if (active) timeout = setTimeout(refresh, 700);
      }
    };

    timeout = setTimeout(refresh, 500);
    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, [preview?.id, preview?.status]);

  useEffect(() => {
    if (!job || !isJobActive(job.status)) return;
    let active = true;
    let timeout: ReturnType<typeof setTimeout>;

    const refresh = async () => {
      try {
        const latest = await getGenerationJob(job.id);
        if (active) {
          setJob(latest);
          setRequestError(null);
        }
      } catch (error) {
        if (active) {
          if (error instanceof Error && /not found/i.test(error.message)) {
            setJob({
              ...job,
              status: 'failed',
              message: 'The service no longer has this job.',
              error: 'The backend restarted or lost the in-memory job. Submit the melody again.',
            });
            setRequestError({
              message: 'The local generation job is no longer available.',
              kind: 'connection',
            });
          } else {
            setRequestError({
              message:
                'The local service connection was interrupted. The job may still be running; reconnecting…',
              kind: 'connection',
            });
          }
        }
      } finally {
        if (active) timeout = setTimeout(refresh, 1000);
      }
    };

    timeout = setTimeout(refresh, 500);
    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, [job?.id, job?.status]);

  const stopPlayer = (player: HTMLAudioElement | null) => {
    if (!player) return;
    player.pause();
    player.currentTime = 0;
  };

  const onAudioPlay = (player: HTMLAudioElement | null) => {
    if (!player) return;
    const current = activeAudioRef.current;
    if (current && current !== player) current.pause();
    activeAudioRef.current = player;
  };

  const chooseFile = (selected: File | null) => {
    previewRequestId.current += 1;
    setPreviewSubmitting(false);
    stopPlayer(inputAudioRef.current);
    stopPlayer(outputAudioRef.current);
    activeAudioRef.current = null;
    setFile(selected);
    setPreview(null);
    setPreviewError(null);
    setJob(null);
    setRequestError(null);
    if (!selected) return;
    if (!/\.(mid|midi)$/i.test(selected.name)) {
      setPreviewError({
        message: 'Choose a MIDI file ending in .mid or .midi.',
        kind: 'validation',
      });
      return;
    }
    if (selected.size > 20 * 1024 * 1024) {
      setPreviewError({
        message: 'MIDI uploads must be 20 MiB or smaller.',
        kind: 'validation',
      });
      return;
    }
    if (serviceAvailable === false) {
      setPreviewError({
        message: 'Start the local generation service, then reload to render an input preview.',
        kind: 'connection',
      });
      return;
    }

    const requestId = previewRequestId.current;
    setPreviewSubmitting(true);
    submitInputPreview(selected)
      .then((result) => {
        if (previewRequestId.current === requestId) {
          setPreview(result);
          setPreviewError(null);
        }
      })
      .catch((error: unknown) => {
        if (previewRequestId.current === requestId) {
          setPreviewError(playerError(error, 'Could not render the input melody.'));
        }
      })
      .finally(() => {
        if (previewRequestId.current === requestId) setPreviewSubmitting(false);
      });
  };

  const generate = async () => {
    if (!file || busy || serviceAvailable === false) return;
    if (!/\.(mid|midi)$/i.test(file.name)) {
      setRequestError({
        message: 'Choose a MIDI file ending in .mid or .midi.',
        kind: 'validation',
      });
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setRequestError({
        message: 'MIDI uploads must be 20 MiB or smaller.',
        kind: 'validation',
      });
      return;
    }
    setSubmitting(true);
    setRequestError(null);
    setJob(null);
    try {
      const queuedJob = await submitGeneration(file, style);
      setJob(queuedJob);
    } catch (error) {
      setRequestError({
        message: error instanceof Error ? error.message : 'The generation request failed.',
        kind: playerError(error, 'The generation request failed.').kind,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const jobStatusColor = job?.status === 'failed'
    ? 'red'
    : job?.status === 'completed'
      ? 'green'
      : 'violet';

  return (
    <Box className="app-shell">
      <Header />
      <Container size="md" py={{ base: 28, sm: 48 }}>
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

          {serviceAvailable === false && (
            <Alert
              color="orange"
              icon={<IconAlertCircle size={18} />}
              title="Local generation service is disconnected"
              role="status"
            >
              Start the backend in Terminal 1, then reload this page. Your
              selected file stays in this browser tab.
            </Alert>
          )}

          <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
            <Stack gap="xl">
              <section aria-labelledby="input-heading">
                <Group gap="sm" mb="md">
                  <span className="step-number">1</span>
                  <Box>
                    <Title id="input-heading" order={2} size="h3">
                      Input melody
                    </Title>
                    <Text size="sm" c="dimmed">
                      Upload a single melody as a MIDI file.
                    </Text>
                  </Box>
                </Group>
                <FileInput
                  label="Melody MIDI file"
                  description="Accepted: .mid or .midi · Up to 20 MiB · Up to 90 seconds"
                  placeholder="Choose a MIDI file"
                  accept=".mid,.midi,audio/midi,audio/x-midi"
                  value={file}
                  onChange={chooseFile}
                  clearable
                  leftSection={<IconUpload size={17} />}
                  aria-label="Upload melody MIDI file"
                  disabled={busy}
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
                    {preview && (
                      <Text size="xs" c="dimmed" mt={6}>
                        MIDI validated: {preview.input_note_count} notes ·{' '}
                        {formatDuration(preview.input_duration_seconds)}
                      </Text>
                    )}
                  </Paper>
                )}
                {previewSubmitting && (
                  <Group gap="xs" mt="md" role="status" aria-live="polite">
                    <Loader size="xs" />
                    <Text size="sm" c="dimmed">Rendering input melody preview…</Text>
                  </Group>
                )}
                {preview && (preview.status === 'queued' || preview.status === 'rendering') && (
                  <Group gap="xs" mt="md" role="status" aria-live="polite">
                    <Loader size="xs" />
                    <Text size="sm" c="dimmed">
                      {preview.status === 'queued' ? 'Input preview queued…' : 'Rendering input melody…'}
                    </Text>
                  </Group>
                )}
                {preview?.status === 'ready' && preview.wav_url && (
                  <Box mt="md">
                    <Text size="sm" fw={600} mb="xs">Input melody</Text>
                    <audio
                      ref={inputAudioRef}
                      className="audio-control"
                      controls
                      preload="metadata"
                      src={preview.wav_url}
                      onPlay={(event) => onAudioPlay(event.currentTarget)}
                      aria-label={`Input melody: ${file?.name ?? preview.filename}`}
                    >
                      Your browser does not support audio playback.
                    </audio>
                  </Box>
                )}
                {previewError && (
                  <Alert
                    mt="md"
                    color={previewError.kind === 'connection' ? 'orange' : 'red'}
                    icon={<IconAlertCircle size={18} />}
                    title={previewError.kind === 'validation'
                      ? 'Input validation error'
                      : previewError.kind === 'connection'
                        ? 'Input preview service error'
                        : 'Input melody rendering failed'}
                    role="alert"
                  >
                    {previewError.message}
                  </Alert>
                )}
                {file && !preview && !previewSubmitting && !previewError && (
                  <Text size="sm" c="dimmed" mt="md">
                    Input audio preview is not available yet.
                  </Text>
                )}
              </section>

              <section aria-labelledby="style-heading">
                <Group gap="sm" mb="md">
                  <span className="step-number">2</span>
                  <Box>
                    <Title id="style-heading" order={2} size="h3">
                      Choose a style
                    </Title>
                    <Text size="sm" c="dimmed">
                      Each option loads its matching trained LoRA adapter.
                    </Text>
                  </Box>
                </Group>
                <SegmentedControl
                  fullWidth
                  value={style}
                  onChange={(value) => setStyle(value as Style)}
                  data={[
                    { label: 'Baroque', value: 'baroque' },
                    { label: 'Romantic', value: 'romantic' },
                  ]}
                  aria-label="Choose accompaniment style"
                  disabled={busy}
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
                  onClick={generate}
                  disabled={!file || busy || serviceAvailable === false}
                  loading={submitting}
                  aria-label="Generate piano accompaniment"
                >
                  Generate accompaniment
                </Button>
              </Group>

              {requestError && (
                <Alert
                  color={requestError.kind === 'connection' ? 'orange' : 'red'}
                  icon={<IconAlertCircle size={18} />}
                  title={requestError.kind === 'connection'
                    ? 'Connection issue'
                    : requestError.kind === 'validation'
                      ? 'Input validation error'
                      : 'Model generation request failed'}
                  role="alert"
                >
                  {requestError.message}
                </Alert>
              )}
            </Stack>
          </Paper>

          <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
            <Group justify="space-between" align="flex-start" mb="md">
              <Box>
                <Text className="eyebrow">OUTPUT</Text>
                <Title order={2} size="h3" mt={6}>Generated result</Title>
              </Box>
              {job && (
                <Badge
                  color={jobStatusColor}
                  variant="light"
                  size="lg"
                  leftSection={isJobActive(job.status)
                    ? <Loader size={12} color="violet" />
                    : job.status === 'completed' ? <IconCheck size={14} /> : undefined}
                >
                  {jobStatusLabel[job.status]}
                </Badge>
              )}
            </Group>

            {!job && !submitting && (
              <Text c="dimmed" size="sm">
                Your generated MIDI and audio will appear here after you choose Generate.
              </Text>
            )}

            {submitting && (
              <Group gap="sm" role="status" aria-live="polite">
                <Loader size="sm" />
                <Text size="sm">Submitting the selected melody for generation…</Text>
              </Group>
            )}

            {job && isJobActive(job.status) && (
              <Group gap="sm" role="status" aria-live="polite" align="flex-start">
                <Loader size="sm" mt={3} />
                <Box>
                  <Text size="sm" fw={600}>{job.message}</Text>
                  <Text size="xs" c="dimmed" mt={4}>
                    No percentage is shown because the generator does not expose
                    measurable progress. Please keep this page open.
                  </Text>
                </Box>
              </Group>
            )}

            {job?.status === 'failed' && (
              <Alert color="red" icon={<IconAlertCircle size={18} />} title="Model generation failed">
                {job.error ?? job.message}
              </Alert>
            )}

            {job?.status === 'completed' && (
              <Stack gap="md">
                <Paper className="result-summary" p="md" radius="md">
                  <Group justify="space-between" align="flex-start" wrap="wrap">
                    <Box>
                      <Group gap="xs">
                        <Title order={3} size="h4">
                          AI {job.style === 'baroque' ? 'Baroque' : 'Romantic'}
                        </Title>
                        <Badge color="violet" variant="light">Trained adapter</Badge>
                      </Group>
                      <Text size="sm" c="dimmed" mt={6}>
                        For {job.filename} · {job.total_output_notes ?? '—'} total MIDI notes ·{' '}
                        {job.melody_notes_matched ?? '—'} melody notes matched ·{' '}
                        {job.accompaniment_notes ?? '—'} additional notes
                      </Text>
                    </Box>
                    <Button
                      component="a"
                      href={job.midi_url}
                      download
                      variant="light"
                      leftSection={<IconDownload size={17} />}
                    >
                      Download MIDI
                    </Button>
                  </Group>
                </Paper>

                {job.accompaniment_notes === 0 && (
                  <Alert color="orange" icon={<IconAlertCircle size={18} />} role="status">
                    Generation completed, but no additional accompaniment was produced.
                  </Alert>
                )}
                {job.accompaniment_notes == null && job.error && (
                  <Alert color="orange" icon={<IconAlertCircle size={18} />}>
                    MIDI is ready, but note matching could not be completed: {job.error}
                  </Alert>
                )}

                {job.audio_status === 'ready' && job.wav_url ? (
                  <Box>
                    <Text size="sm" fw={600} mb="xs">
                      AI {job.style === 'baroque' ? 'Baroque' : 'Romantic'}
                    </Text>
                    <audio
                      ref={outputAudioRef}
                      className="audio-control"
                      controls
                      preload="metadata"
                      src={job.wav_url}
                      onPlay={(event) => onAudioPlay(event.currentTarget)}
                      aria-label={`AI ${job.style === 'baroque' ? 'Baroque' : 'Romantic'} output audio for ${job.filename}`}
                    >
                      Your browser does not support audio playback.
                    </audio>
                    <Anchor href={job.wav_url} download size="sm" mt="xs" display="inline-block">
                      Download WAV
                    </Anchor>
                  </Box>
                ) : (
                  <Alert
                    color="orange"
                    icon={<IconAlertCircle size={18} />}
                    title="Output audio rendering failed"
                  >
                    MIDI ready; audio rendering unavailable/failed
                    {job.audio_error ? `: ${job.audio_error}` : '.'}
                  </Alert>
                )}
                <Text size="xs" c="dimmed">
                  Melody matching uses one-to-one pitch, onset (25 ms), and duration
                  (50 ms) tolerances. Preserved melody notes are not counted as
                  accompaniment.
                </Text>
              </Stack>
            )}
          </Paper>

          <Text size="xs" c="dimmed" ta="center">
            Local research demo · The melody is held fixed; this is accompaniment
            generation, not full style transfer.
          </Text>
        </Stack>
      </Container>
    </Box>
  );
}
