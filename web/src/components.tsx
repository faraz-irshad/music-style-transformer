import { ActionIcon, Badge, Box, Container, Group, Text, Tooltip, useComputedColorScheme, useMantineColorScheme, Loader, Paper, Title } from '@mantine/core';
import { IconMoon, IconMusic, IconSun, IconPlayerPause, IconPlayerPlay } from '@tabler/icons-react';
import { useFlowStore } from './store';
import { useEffect, useRef, useState } from 'react';

export function Header() {
  const { setColorScheme } = useMantineColorScheme();
  const computedColorScheme = useComputedColorScheme('light', { getInitialValueInEffect: true });
  const mode = useFlowStore((state) => state.health.mode);
  const dark = computedColorScheme === 'dark';

  return (
    <Box className="site-header">
      <Container size="md" py="md">
        <Group justify="space-between" gap="md" wrap="nowrap" className="header-layout">
          <Group gap="sm" wrap="nowrap" className="header-brand">
            <span className="brand-mark" aria-hidden="true">
              <IconMusic size={21} stroke={2.2} />
            </span>
            <Box>
              <Text fw={750} size="sm" className="brand-name">
                Piano Accompaniment
              </Text>
              <Text size="xs" c="dimmed" mt={2}>
                ELTE Budapest · BSc thesis
              </Text>
            </Box>
          </Group>
          <Group gap="sm" wrap="nowrap" className="header-tools">
            <Badge className="mode-badge" variant="light" color="violet">
              {mode === 'demo' ? 'Demo · replaying saved results' : 'Live local inference'}
            </Badge>
            <Tooltip label={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
              <ActionIcon
                variant="subtle"
                color="violet"
                size="lg"
                radius="xl"
                aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
                onClick={() => setColorScheme(dark ? 'light' : 'dark')}
              >
                {dark ? <IconSun size={19} /> : <IconMoon size={19} />}
              </ActionIcon>
            </Tooltip>
          </Group>
        </Group>
      </Container>
    </Box>
  );
}

type AudioPlayerCardProps = {
  src?: string;
  title: string;
  subtitle: string;
  accent: 'violet' | 'amber';
  loading?: boolean;
  onPlay?: (player: HTMLAudioElement) => void;
};

const formatTime = (seconds: number) => {
  if (!Number.isFinite(seconds)) return '0:00';
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
};

export function AudioPlayerCard({
  src,
  title,
  subtitle,
  accent,
  loading = false,
  onPlay,
}: AudioPlayerCardProps) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    const audio = audioRef.current;
    return () => {
      if (!audio) return;
      audio.pause();
      audio.currentTime = 0;
    };
  }, []);

  const togglePlayback = () => {
    const audio = audioRef.current;
    if (!audio || !src || loading) return;
    if (audio.paused) {
      if (audio.ended) audio.currentTime = 0;
      onPlay?.(audio);
      void audio.play().catch(() => setPlaying(false));
    } else {
      audio.pause();
    }
  };

  return (
    <Paper className={`audio-card audio-card-${accent}`} p="lg" radius="lg">
      <div className="audio-card-heading">
        <div className="audio-card-copy">
          <Text size="xs" className="audio-card-subtitle">{subtitle}</Text>
          <Title order={3} size="h4" mt={4}>{title}</Title>
        </div>
        <span className="audio-card-orb" aria-hidden="true" />
      </div>
      {src && (
        <audio
          ref={audioRef}
          className="audio-native"
          src={src}
          preload="metadata"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
          onLoadedMetadata={(event) => setDuration(event.currentTarget.duration)}
          onDurationChange={(event) => setDuration(event.currentTarget.duration)}
        />
      )}
      {!src && loading ? (
        <div className="audio-state" role="status" aria-live="polite">
          <Loader size="sm" />
          <Text size="sm" c="dimmed">Preparing audio preview…</Text>
        </div>
      ) : !src ? (
        <div className="audio-state">
          <Text size="sm" c="dimmed">
            {title === 'Input melody' ? 'Input audio unavailable' : 'Audio unavailable'}
          </Text>
        </div>
      ) : (
        <div className="audio-controls">
          <ActionIcon
            className="audio-play-button"
            variant="filled"
            color={accent === 'violet' ? 'violet' : 'orange'}
            size={42}
            radius="xl"
            onClick={togglePlayback}
            aria-label={playing ? `Pause ${title}` : `Play ${title}`}
          >
            {playing ? <IconPlayerPause size={19} /> : <IconPlayerPlay size={19} />}
          </ActionIcon>
          <span className="audio-time">{formatTime(currentTime)}</span>
          <input
            className="audio-seek"
            type="range"
            min={0}
            max={duration || 0}
            step={0.1}
            value={Math.min(currentTime, duration || 0)}
            aria-label={`Seek ${title}`}
            onChange={(event) => {
              const nextTime = Number(event.currentTarget.value);
              if (audioRef.current) audioRef.current.currentTime = nextTime;
              setCurrentTime(nextTime);
            }}
          />
          <span className="audio-time">{formatTime(duration)}</span>
        </div>
      )}
    </Paper>
  );
}
