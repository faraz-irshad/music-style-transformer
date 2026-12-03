import { useRef, useState, type DragEvent, type KeyboardEvent, useEffect } from 'react';
import { Alert, Box, Button, Group, Paper, Stack, Text, Title, Loader, SimpleGrid } from '@mantine/core';
import { IconAlertCircle, IconArrowRight, IconMusic, IconPiano, IconUpload, IconX, IconCheck, IconDownload, IconPlus } from '@tabler/icons-react';
import { useFlowStore } from './store';
import { AudioPlayerCard } from './components';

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
  const [dragging, setDragging] = useState(false);
  const styleGroupRef = useRef<HTMLDivElement>(null);

  const chooseDroppedFile = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);
    if (!submitting) setFile(event.dataTransfer.files[0] ?? null);
  };

  const onStyleKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    const nextStyle = style === 'baroque' ? 'romantic' : 'baroque';
    setStyle(nextStyle);
    styleGroupRef.current
      ?.querySelector<HTMLButtonElement>(`[data-style="${nextStyle}"]`)
      ?.focus();
  };

  return (
    <Stack gap="xl" className="stagger">
      <Box>
        <Text className="eyebrow">YOUR MELODY, REIMAGINED</Text>
        <Title order={1} mt={8} className="page-title">
          Create a <span className="gradient-text">piano accompaniment</span>
        </Title>
        <Text c="dimmed" mt="sm" maw={640} className="hero-subline">
          Your melody stays yours. Choose a musical era and let a new piano
          accompaniment take shape.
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
            <label
              className={`dropzone${dragging ? ' is-dragging' : ''}${submitting ? ' is-disabled' : ''}`}
              onDragOver={(event) => {
                event.preventDefault();
                if (!submitting) setDragging(true);
              }}
              onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                  setDragging(false);
                }
              }}
              onDrop={chooseDroppedFile}
              onKeyDown={(event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault();
                  event.currentTarget.querySelector('input')?.click();
                }
              }}
              tabIndex={submitting ? -1 : 0}
              aria-label="Choose or drop a melody MIDI file"
            >
              <input
                className="visually-hidden"
                type="file"
                accept=".mid,.midi"
                aria-label="Upload melody MIDI file"
                disabled={submitting}
                tabIndex={-1}
                onChange={(event) => {
                  setFile(event.currentTarget.files?.[0] ?? null);
                  event.currentTarget.value = '';
                }}
              />
              <span className="dropzone-icon"><IconUpload size={23} /></span>
              <span className="dropzone-title">
                {file ? 'Choose a different melody' : 'Drop your MIDI file here'}
              </span>
              <span className="dropzone-copy">or browse files · .mid or .midi · up to 20 MiB</span>
            </label>
            {file && (
              <div className="file-chip">
                <IconMusic size={19} aria-hidden="true" />
                <span className="file-chip-name">{file.name}</span>
                <span className="file-chip-size">{formatSize(file.size)}</span>
                <button
                  type="button"
                  className="icon-button file-remove"
                  aria-label={`Remove ${file.name}`}
                  disabled={submitting}
                  onClick={() => setFile(null)}
                >
                  <IconX size={17} />
                </button>
              </div>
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
            <div className="style-cards" role="radiogroup" aria-label="Choose accompaniment style" ref={styleGroupRef}>
              <button
                type="button"
                role="radio"
                aria-checked={style === 'baroque'}
                tabIndex={style === 'baroque' ? 0 : -1}
                data-style="baroque"
                className={`style-card${style === 'baroque' ? ' is-selected' : ''}`}
                disabled={submitting}
                onClick={() => setStyle('baroque')}
                onKeyDown={onStyleKeyDown}
              >
                <IconMusic size={23} aria-hidden="true" />
                <span className="style-card-title">Baroque</span>
                <span className="style-card-composers">Bach · Scarlatti · Handel</span>
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={style === 'romantic'}
                tabIndex={style === 'romantic' ? 0 : -1}
                data-style="romantic"
                className={`style-card${style === 'romantic' ? ' is-selected' : ''}`}
                disabled={submitting}
                onClick={() => setStyle('romantic')}
                onKeyDown={onStyleKeyDown}
              >
                <IconPiano size={23} aria-hidden="true" />
                <span className="style-card-title">Romantic</span>
                <span className="style-card-composers">Chopin · Liszt</span>
              </button>
            </div>
          </section>

          <Group justify="space-between" align="center" wrap="wrap" gap="md">
            <Text size="sm" c="dimmed" maw={390}>
              A fresh arrangement, shaped around your melody.
            </Text>
            <Button
              size="md"
              rightSection={<IconArrowRight size={19} />}
              className="generate-button"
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

const statusLabels = {
  queued: 'Queued',
  generating: 'Generating',
  rendering: 'Rendering output audio',
  completed: 'Completed',
  failed: 'Failed',
} as const;

const formatDuration = (seconds: number) => `${seconds.toFixed(1)} seconds`;
const steps = ['Queued', 'Generating', 'Rendering'];

export function JobStatusPage() {
  const job = useFlowStore((state) => state.job);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);

  if (!job) return null;
  const activeStep = job.status === 'queued' ? 0 : job.status === 'generating' ? 1 : 2;
  const timeLabel = `${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`;

  return (
    <Stack gap="xl" className="stagger">
      <Box>
        <Text className="eyebrow">GENERATION</Text>
        <Title order={1} mt={8} className="page-title">Job status</Title>
      </Box>
      <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
        <Stack gap="lg">
          <section aria-labelledby="input-heading">
            <Title id="input-heading" order={2} size="h3">Input melody</Title>
            <div className="summary-chips">
              <span className="summary-chip filename-chip">{job.filename}</span>
              <span className="summary-chip">{job.style === 'baroque' ? 'Baroque' : 'Romantic'}</span>
              <span className="summary-chip">{job.input_note_count} notes</span>
              <span className="summary-chip">{formatDuration(job.input_duration_seconds)}</span>
            </div>
          </section>

          <section aria-labelledby="status-heading">
            <Title id="status-heading" order={2} size="h3">Generation status</Title>
            <div className="job-stepper" aria-label={`Current step: ${statusLabels[job.status]}`}>
              {steps.map((step, index) => {
                const complete = index < activeStep;
                const active = index === activeStep;
                return (
                  <div className={`job-step${complete ? ' is-complete' : ''}`} key={step}>
                    <span className={`job-step-indicator${complete ? ' is-complete' : ''}${active ? ' is-active' : ''}`}>
                      {complete ? <IconCheck size={15} /> : active ? <span className="pulse-dot" /> : null}
                    </span>
                    <span className={active || complete ? 'job-step-label is-current' : 'job-step-label'}>
                      {step}
                    </span>
                  </div>
                );
              })}
            </div>
            <div className="job-progress-track" aria-hidden="true">
              <span className="job-progress-shimmer" />
            </div>
            <div className="job-elapsed">
              <Text size="xs" c="dimmed">Elapsed</Text>
              <Text size="sm" fw={650} className="timer-value">{timeLabel}</Text>
            </div>
            <Group gap="sm" mt="md" role="status" aria-live="polite" align="flex-start">
              <Loader size="sm" mt={3} />
              <Box>
                <Text size="sm" fw={600}>{statusLabels[job.status]}</Text>
                <Text size="sm" mt={4}>{job.message}</Text>
                <Text size="xs" c="dimmed" mt={8}>
                  No percentage is shown because the generator does not expose
                  measurable progress. Please keep this page open.
                </Text>
              </Box>
            </Group>
          </section>
        </Stack>
      </Paper>
    </Stack>
  );
}

function AnimatedNumber({ value }: { value: number | null }) {
  const [displayValue, setDisplayValue] = useState(() => {
    const reducedMotion = typeof window !== 'undefined'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (value === null) return 0;
    return reducedMotion ? value : 0;
  });

  useEffect(() => {
    if (value === null) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reducedMotion) {
      setDisplayValue(value);
      return;
    }

    let frame = 0;
    const startedAt = performance.now();
    const animate = (now: number) => {
      const progress = Math.min((now - startedAt) / 600, 1);
      setDisplayValue(Math.round(value * progress));
      if (progress < 1) frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [value]);

  return <>{value === null ? '—' : displayValue.toLocaleString()}</>;
}

export function ResultPage() {
  const job = useFlowStore((state) => state.job);
  const preview = useFlowStore((state) => state.preview);
  const newMelody = useFlowStore((state) => state.newMelody);
  const closeApp = useFlowStore((state) => state.closeApp);
  const activeAudioRef = useRef<HTMLAudioElement | null>(null);

  if (!job) return null;

  const onAudioPlay = (player: HTMLAudioElement) => {
    if (activeAudioRef.current && activeAudioRef.current !== player) {
      activeAudioRef.current.pause();
    }
    activeAudioRef.current = player;
  };
  const inputReady = preview?.status === 'ready' && preview.wav_url;
  const previewPending = preview?.status === 'queued' || preview?.status === 'rendering';
  const styleName = job.style === 'baroque' ? 'Baroque' : 'Romantic';
  const matchRate = job.melody_notes_matched === null || job.input_note_count === 0
    ? 0
    : Math.min(100, (job.melody_notes_matched / job.input_note_count) * 100);

  return (
    <Stack gap="xl" className="stagger">
      <Box>
        <Text className="eyebrow">YOUR NEW ARRANGEMENT</Text>
        <Title order={1} mt={8} className="page-title">Made around your melody</Title>
        <Text c="dimmed" mt="xs" style={{ overflowWrap: 'anywhere' }}>{job.filename}</Text>
      </Box>

      <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
        <AudioPlayerCard
          src={inputReady ? preview.wav_url : undefined}
          loading={Boolean(previewPending)}
          title="Input melody"
          subtitle="ORIGINAL"
          accent="violet"
          onPlay={onAudioPlay}
        />
        <AudioPlayerCard
          src={job.wav_url}
          title={`AI ${styleName} accompaniment`}
          subtitle={`${styleName.toUpperCase()} ARRANGEMENT`}
          accent="amber"
          onPlay={onAudioPlay}
        />
      </SimpleGrid>

      <section aria-label="Generation validation">
        <Text className="eyebrow" mb="sm">MELODY VALIDATION</Text>
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="md">
          <div className="stat-tile stat-primary">
            <Text size="sm" c="dimmed">Melody kept</Text>
            <div className="stat-value">
              <AnimatedNumber value={job.melody_notes_matched} />
              <span className="stat-of">of {job.input_note_count.toLocaleString()}</span>
            </div>
            <div
              className="stat-progress"
              role="progressbar"
              aria-label="Melody notes kept"
              aria-valuemin={0}
              aria-valuemax={Math.max(1, job.input_note_count)}
              aria-valuenow={Math.min(
                job.melody_notes_matched ?? 0,
                Math.max(1, job.input_note_count),
              )}
            >
              <span style={{ width: `${matchRate}%` }} />
            </div>
          </div>
          <div className="stat-tile">
            <Text size="sm" c="dimmed">Accompaniment added</Text>
            <div className="stat-value">
              <AnimatedNumber value={job.accompaniment_notes} />
              <span className="stat-of">notes</span>
            </div>
          </div>
          <div className="stat-tile">
            <Text size="sm" c="dimmed">Total notes</Text>
            <div className="stat-value">
              <AnimatedNumber value={job.total_output_notes} />
              <span className="stat-of">in output</span>
            </div>
          </div>
        </SimpleGrid>
        {job.melody_notes_matched != null
          && job.melody_notes_matched < job.input_note_count && (
            <Text className="validation-note" size="sm" mt="sm">
              Some melody notes were not matched in the output.
            </Text>
          )}
      </section>

      <Group gap="sm" wrap="wrap" className="result-actions">
        <Button
          component="a"
          href={job.midi_url}
          download
          variant="light"
          leftSection={<IconDownload size={17} />}
          className="secondary-button"
        >
          Download MIDI
        </Button>
        <Button
          component="a"
          href={job.wav_url}
          download
          variant="light"
          leftSection={<IconDownload size={17} />}
          className="secondary-button"
        >
          Download WAV
        </Button>
        <span className="action-spacer" />
        <Button onClick={newMelody} leftSection={<IconPlus size={17} />}>
          New melody
        </Button>
        <Button variant="subtle" color="gray" onClick={closeApp} leftSection={<IconX size={17} />}>
          Close app
        </Button>
      </Group>
    </Stack>
  );
}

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

export function ClosedPage() {
  return (
    <Stack align="center" justify="center" mih="50vh" className="closed-page">
      <span className="closed-mark" aria-hidden="true"><IconCheck size={30} stroke={2.5} /></span>
      <Title order={1} className="page-title">Session ended</Title>
      <Text c="dimmed">You can close this tab.</Text>
    </Stack>
  );
}
