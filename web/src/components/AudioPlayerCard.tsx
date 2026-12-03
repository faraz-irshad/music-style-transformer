import { useEffect, useRef, useState } from 'react';
import { ActionIcon, Loader, Paper, Text, Title } from '@mantine/core';
import { IconPlayerPause, IconPlayerPlay } from '@tabler/icons-react';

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
