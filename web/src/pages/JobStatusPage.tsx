import { Box, Group, Loader, Paper, Stack, Text, Title } from '@mantine/core';
import { useFlowStore } from '../store/flow';

const statusLabels = {
  queued: 'Queued',
  generating: 'Generating',
  rendering: 'Rendering output audio',
  completed: 'Completed',
  failed: 'Failed',
} as const;

const formatDuration = (seconds: number) => `${seconds.toFixed(1)} seconds`;

export function JobStatusPage() {
  const job = useFlowStore((state) => state.job);
  if (!job) return null;

  return (
    <Stack gap="xl">
      <Box>
        <Text className="eyebrow">GENERATION</Text>
        <Title order={1} mt={8} className="page-title">Job status</Title>
      </Box>
      <Paper className="workflow-card" p={{ base: 'md', sm: 'xl' }} radius="lg">
        <Stack gap="lg">
          <section aria-labelledby="input-heading">
            <Title id="input-heading" order={2} size="h3">Input melody</Title>
            <Text size="sm" c="dimmed" mt="xs" style={{ overflowWrap: 'anywhere' }}>
              {job.filename}
            </Text>
            <Text size="sm" c="dimmed" mt={4}>
              {job.style === 'baroque' ? 'Baroque' : 'Romantic'} · {job.input_note_count} notes ·{' '}
              {formatDuration(job.input_duration_seconds)}
            </Text>
          </section>

          <section aria-labelledby="status-heading">
            <Title id="status-heading" order={2} size="h3">Generation status</Title>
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
