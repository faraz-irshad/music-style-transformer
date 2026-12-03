import { useEffect, useState } from 'react';
import { Box, Group, Loader, Paper, Stack, Text, Title } from '@mantine/core';
import { IconCheck } from '@tabler/icons-react';
import { useFlowStore } from '../store/flow';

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
