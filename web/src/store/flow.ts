import { create } from 'zustand';
import {
  getGenerationJob,
  getInputPreview,
  getServiceHealth,
  ServiceRequestError,
  submitGeneration,
  submitInputPreview,
  type GenerationJob,
  type InputPreview,
} from '../services/api';

type Style = 'baroque' | 'romantic';
type Phase = 'upload' | 'status' | 'result' | 'error' | 'closed';
type FlowError = {
  kind:
    | 'invalid_file'
    | 'submission_rejected'
    | 'job_failed'
    | 'no_accompaniment'
    | 'render_failed'
    | 'connection';
  title: string;
  reason: string;
  midiUrl?: string;
};
type Health = {
  available: boolean | null;
  mode?: string;
  demoReady?: boolean | null;
};

type FlowState = {
  phase: Phase;
  file: File | null;
  style: Style;
  submitting: boolean;
  job: GenerationJob | null;
  preview: InputPreview | null;
  health: Health;
  error: FlowError | null;
  checkService: () => Promise<void>;
  setFile: (file: File | null) => void;
  setStyle: (style: Style) => void;
  generate: () => Promise<void>;
  tryAgain: () => void;
  newMelody: () => void;
  closeApp: () => void;
};

let jobTimer: ReturnType<typeof setTimeout> | null = null;
let previewTimer: ReturnType<typeof setTimeout> | null = null;
let runId = 0;

function stopTimers() {
  if (jobTimer) clearTimeout(jobTimer);
  if (previewTimer) clearTimeout(previewTimer);
  jobTimer = null;
  previewTimer = null;
  runId += 1;
}

function invalidFile(reason: string): FlowError {
  return { kind: 'invalid_file', title: 'Invalid MIDI file', reason };
}

function submissionError(error: unknown): FlowError {
  if (error instanceof ServiceRequestError && [400, 413].includes(error.status)) {
    return invalidFile(error.message);
  }
  if (error instanceof ServiceRequestError && error.status === 429) {
    return {
      kind: 'submission_rejected',
      title: 'Generation request rejected',
      reason: 'The generation queue is full. Try again shortly.',
    };
  }
  return {
    kind: 'submission_rejected',
    title: 'Generation request rejected',
    reason: error instanceof Error ? error.message : 'The generation request failed.',
  };
}

export const useFlowStore = create<FlowState>((set, get) => {
  const stopWithError = (error: FlowError) => {
    stopTimers();
    set({ phase: 'error', error, submitting: false });
  };

  const startPreviewPolling = (jobId: string, previewId: string, token: number) => {
    const poll = async () => {
      const state = get();
      if (
        token !== runId
        || !['status', 'result'].includes(state.phase)
        || state.job?.id !== jobId
        || state.preview?.id !== previewId
        || state.preview.status === 'ready'
        || state.preview.status === 'failed'
      ) return;

      try {
        const latest = await getInputPreview(previewId);
        const current = get();
        if (
          token !== runId
          || !['status', 'result'].includes(current.phase)
          || current.job?.id !== jobId
          || current.preview?.id !== previewId
        ) return;
        set({ preview: latest });
        if (latest.status === 'ready' || latest.status === 'failed') return;
      } catch {
        // Preview failures are non-blocking; continue polling while the flow is active.
      }

      if (token === runId) previewTimer = setTimeout(poll, 700);
    };

    previewTimer = setTimeout(poll, 700);
  };

  const startJobPolling = (jobId: string, token: number) => {
    let consecutiveFailures = 0;

    const poll = async () => {
      const state = get();
      if (token !== runId || state.phase !== 'status' || state.job?.id !== jobId) return;

      try {
        const latest = await getGenerationJob(jobId);
        const current = get();
        if (token !== runId || current.phase !== 'status' || current.job?.id !== jobId) return;
        consecutiveFailures = 0;
        set({ job: latest });

        if (latest.status === 'failed') {
          stopWithError({
            kind: 'job_failed',
            title: 'Generation failed',
            reason: latest.error ?? latest.message,
          });
          return;
        }
        if (latest.status === 'completed') {
          if (latest.accompaniment_notes === 0) {
            stopWithError({
              kind: 'no_accompaniment',
              title: 'No accompaniment was generated',
              reason: 'The generation completed without adding any accompaniment notes.',
            });
          } else if (latest.audio_status !== 'ready') {
            stopWithError({
              kind: 'render_failed',
              title: 'Audio rendering failed',
              reason: latest.audio_error ?? 'Audio rendering failed.',
              midiUrl: latest.midi_url,
            });
          } else {
            set({ phase: 'result' });
          }
          return;
        }
      } catch (error) {
        const current = get();
        if (token !== runId || current.phase !== 'status' || current.job?.id !== jobId) return;
        if (error instanceof ServiceRequestError && error.status === 404) {
          stopWithError({
            kind: 'job_failed',
            title: 'Generation job unavailable',
            reason: 'The service no longer has this job (it may have restarted).',
          });
          return;
        }
        consecutiveFailures += 1;
        if (consecutiveFailures >= 8) {
          stopWithError({
            kind: 'connection',
            title: 'Connection lost',
            reason: error instanceof Error
              ? error.message
              : 'The service could not be reached after 8 consecutive attempts.',
          });
          return;
        }
      }

      if (token === runId) jobTimer = setTimeout(poll, 1000);
    };

    jobTimer = setTimeout(poll, 1000);
  };

  return {
    phase: 'upload',
    file: null,
    style: 'baroque',
    submitting: false,
    job: null,
    preview: null,
    health: { available: null },
    error: null,
    checkService: async () => {
      try {
        const health = await getServiceHealth();
        set({
          health: {
            available: true,
            mode: health.mode,
            demoReady: health.demo_ready,
          },
        });
      } catch {
        set({ health: { available: false } });
      }
    },
    setFile: (file) => set({ file }),
    setStyle: (style) => set({ style }),
    generate: async () => {
      const { file, style, phase, submitting } = get();
      if (!file || submitting || phase !== 'upload') return;
      if (!/\.(mid|midi)$/i.test(file.name)) {
        set({ phase: 'error', error: invalidFile('Choose a MIDI file ending in .mid or .midi.') });
        return;
      }
      if (file.size > 20 * 1024 * 1024) {
        set({ phase: 'error', error: invalidFile('MIDI uploads must be 20 MiB or smaller.') });
        return;
      }

      stopTimers();
      const token = runId;
      set({ submitting: true, error: null, preview: null, job: null });
      let submittedPreview: InputPreview | null = null;
      try {
        try {
          submittedPreview = await submitInputPreview(file);
          if (token === runId && get().phase === 'upload') set({ preview: submittedPreview });
        } catch {
          submittedPreview = null;
        }

        const job = await submitGeneration(file, style);
        if (token !== runId || get().phase !== 'upload') return;
        set({ phase: 'status', job, submitting: false });
        startJobPolling(job.id, token);
        if (submittedPreview) startPreviewPolling(job.id, submittedPreview.id, token);
      } catch (error) {
        if (token === runId && get().phase === 'upload') {
          set({ phase: 'error', error: submissionError(error) });
        }
      } finally {
        if (token === runId) set({ submitting: false });
      }
    },
    tryAgain: () => {
      stopTimers();
      set({
        phase: 'upload',
        submitting: false,
        job: null,
        preview: null,
        error: null,
      });
    },
    newMelody: () => {
      stopTimers();
      set({
        phase: 'upload',
        file: null,
        style: 'baroque',
        submitting: false,
        job: null,
        preview: null,
        error: null,
      });
    },
    closeApp: () => {
      stopTimers();
      set({
        phase: 'closed',
        file: null,
        style: 'baroque',
        submitting: false,
        job: null,
        preview: null,
        health: { available: null },
        error: null,
      });
      window.close();
    },
  };
});
