import { useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import {
  Alert,
  Box,
  Button,
  Group,
  Paper,
  Stack,
  Text,
  Title,
} from '@mantine/core';
import {
  IconAlertCircle,
  IconArrowRight,
  IconMusic,
  IconPiano,
  IconUpload,
  IconX,
} from '@tabler/icons-react';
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
