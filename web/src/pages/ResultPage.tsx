import { useEffect, useRef, useState } from 'react';
import { Box, Button, Group, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { IconDownload, IconPlus, IconX } from '@tabler/icons-react';
import { AudioPlayerCard } from '../components/AudioPlayerCard';
import { useFlowStore } from '../store/flow';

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
