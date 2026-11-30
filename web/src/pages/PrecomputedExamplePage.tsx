import { useEffect, useState } from 'react';
import { Alert, Badge, Box, Group, Loader, Stack, Text, Title } from '@mantine/core';
import { IconAlertCircle } from '@tabler/icons-react';
import { ABToggle } from '../components/ABToggle';
import { ComparisonGrid } from '../components/ComparisonGrid';
import { MelodySelector } from '../components/MelodySelector';
import { MethodPanel } from '../components/MethodPanel';
import { useStore, type DemoIndex } from '../store';

export function PrecomputedExamplePage() {
  const index = useStore((state) => state.index);
  const selectedMelodyId = useStore((state) => state.selectedMelodyId);
  const setIndex = useStore((state) => state.setIndex);
  const setSelectedMelodyId = useStore((state) => state.setSelectedMelodyId);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    const loadIndex = async () => {
      try {
        const response = await fetch('/demo/index.json');
        if (!response.ok) {
          throw new Error(`Could not load precomputed examples (${response.status}).`);
        }
        const result = await response.json() as DemoIndex;
        if (!Array.isArray(result.melodies) || !Array.isArray(result.layers)) {
          throw new Error('The precomputed example index has an invalid format.');
        }
        if (active) {
          setIndex(result);
          setSelectedMelodyId(result.melodies[0]?.melody_id ?? null);
          setError(null);
        }
      } catch (loadError) {
        if (active) {
          setError(
            loadError instanceof Error
              ? loadError.message
              : 'Could not load precomputed examples.',
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    };

    void loadIndex();
    return () => {
      active = false;
    };
  }, [setIndex, setSelectedMelodyId]);

  const selectedMelody = index?.melodies.find(
    (melody) => melody.melody_id === selectedMelodyId,
  );
  const hasExamples = Boolean(index && !index._empty && index.melodies.length > 0);

  return (
    <Stack gap="xl">
      <Box>
        <Group justify="space-between" align="center" gap="sm">
          <Box>
            <Text className="eyebrow">SAVED RESULTS</Text>
            <Title order={1} mt={8} className="page-title">
              Precomputed examples
            </Title>
          </Box>
          <Badge color="gray" variant="light" size="lg">
            Precomputed example
          </Badge>
        </Group>
        <Text c="dimmed" mt="sm" maw={680}>
          These saved outputs are examples from prior runs, not live model
          generation. This page never fabricates demo audio.
        </Text>
      </Box>

      {loading && (
        <Group gap="sm" role="status" aria-live="polite">
          <Loader size="sm" />
          <Text size="sm">Loading saved examples…</Text>
        </Group>
      )}

      {error && (
        <Alert
          color="red"
          icon={<IconAlertCircle size={18} />}
          title="Precomputed examples unavailable"
          role="alert"
        >
          {error}
        </Alert>
      )}

      {!loading && !error && !hasExamples && (
        <Alert color="gray" title="No precomputed examples are available">
          Add real saved outputs to the demo index to display them here.
        </Alert>
      )}

      {hasExamples && index && selectedMelody && (
        <Stack gap="lg">
          <MelodySelector />
          <ABToggle outputs={selectedMelody.outputs} />
          <ComparisonGrid outputs={selectedMelody.outputs} layers={index.layers} />
          <MethodPanel summary={index.summary} />
        </Stack>
      )}
    </Stack>
  );
}
