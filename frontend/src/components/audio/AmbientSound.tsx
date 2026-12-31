import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { VolumeX } from 'lucide-react';

const YOUTUBE_VIDEO_ID = 'xpZgtFhDbss';
const START_SECONDS = 16;
const TARGET_VOLUME = 34; // 0-100 YouTube scale
const FADE_IN_MS = 1600;

interface AmbientSoundContextValue {
  playing: boolean;
  ready: boolean;
  toggle: () => void;
}

const AmbientSoundContext = createContext<AmbientSoundContextValue>({
  playing: false,
  ready: false,
  toggle: () => {},
});

declare global {
  interface Window {
    YT?: {
      Player: new (
        element: HTMLElement | string,
        config: {
          height: string | number;
          width: string | number;
          videoId: string;
          playerVars?: Record<string, string | number>;
          events?: {
            onReady?: (e: { target: YTPlayer }) => void;
            onStateChange?: (e: { data: number; target: YTPlayer }) => void;
            onError?: () => void;
          };
        }
      ) => YTPlayer;
      PlayerState?: {
        ENDED: number;
        PLAYING: number;
        PAUSED: number;
      };
    };
    onYouTubeIframeAPIReady?: () => void;
  }
}

interface YTPlayer {
  playVideo: () => void;
  pauseVideo: () => void;
  seekTo: (seconds: number, allowSeekAhead?: boolean) => void;
  setVolume: (volume: number) => void;
  unMute: () => void;
  destroy: () => void;
}

export function AmbientSoundProvider({ children }: { children: React.ReactNode }) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const playerRef = useRef<YTPlayer | null>(null);
  const fadeRafRef = useRef<number | null>(null);
  const pendingPlayRef = useRef(false);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);

  const cancelFade = useCallback(() => {
    if (fadeRafRef.current !== null) {
      cancelAnimationFrame(fadeRafRef.current);
      fadeRafRef.current = null;
    }
  }, []);

  const startFadeIn = useCallback(
    (player: YTPlayer) => {
      cancelFade();
      player.unMute?.();
      player.setVolume(0);
      const start = performance.now();

      const step = (now: number) => {
        const progress = Math.min(1, (now - start) / FADE_IN_MS);
        const eased = 1 - Math.pow(1 - progress, 2);
        try {
          player.setVolume(Math.round(eased * TARGET_VOLUME));
        } catch {
          cancelFade();
          return;
        }
        if (progress < 1) {
          fadeRafRef.current = requestAnimationFrame(step);
        } else {
          fadeRafRef.current = null;
        }
      };
      fadeRafRef.current = requestAnimationFrame(step);
    },
    [cancelFade]
  );

  const initPlayer = useCallback(() => {
    if (!hostRef.current || !window.YT?.Player || playerRef.current) return;
    playerRef.current = new window.YT.Player(hostRef.current, {
      height: 1,
      width: 1,
      videoId: YOUTUBE_VIDEO_ID,
      playerVars: {
        autoplay: 0,
        controls: 0,
        disablekb: 1,
        fs: 0,
        loop: 1,
        modestbranding: 1,
        playsinline: 1,
        rel: 0,
        start: START_SECONDS,
        origin: window.location.origin,
      },
      events: {
        onReady: (e) => {
          setReady(true);
          try {
            e.target.setVolume(0);
            if (pendingPlayRef.current) {
              pendingPlayRef.current = false;
              e.target.seekTo(START_SECONDS, true);
              e.target.playVideo();
              startFadeIn(e.target);
              setPlaying(true);
            }
          } catch {
            // Allow manual retry on next click
          }
        },
        onStateChange: (e) => {
          const YTState = window.YT?.PlayerState;
          if (!YTState) return;
          if (e.data === YTState.ENDED) {
            try {
              e.target.seekTo(START_SECONDS, true);
              e.target.playVideo();
            } catch {
              setPlaying(false);
            }
          } else if (e.data === YTState.PLAYING) {
            setPlaying(true);
          } else if (e.data === YTState.PAUSED) {
            setPlaying(false);
          }
        },
        onError: () => {
          cancelFade();
          pendingPlayRef.current = false;
          setPlaying(false);
        },
      },
    });
  }, [cancelFade, startFadeIn]);

  useEffect(() => {
    if (window.YT?.Player) {
      initPlayer();
    } else {
      const existingScript = document.querySelector('script[data-yt-iframe-api="true"]');
      const prevReady = window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady = () => {
        prevReady?.();
        initPlayer();
      };
      if (!existingScript) {
        const script = document.createElement('script');
        script.src = 'https://www.youtube.com/iframe_api';
        script.async = true;
        script.dataset.ytIframeApi = 'true';
        document.head.appendChild(script);
      }
    }

    return () => {
      cancelFade();
      try {
        playerRef.current?.destroy();
      } catch {
        // Ignore teardown errors
      }
      playerRef.current = null;
    };
  }, [cancelFade, initPlayer]);

  const toggle = useCallback(() => {
    const player = playerRef.current;
    if (!player || !ready) {
      pendingPlayRef.current = !pendingPlayRef.current;
      return;
    }

    if (playing) {
      cancelFade();
      try {
        player.pauseVideo();
      } catch {
        // Ignore pause errors
      }
      setPlaying(false);
    } else {
      try {
        player.seekTo(START_SECONDS, true);
        player.playVideo();
        startFadeIn(player);
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    }
  }, [cancelFade, playing, ready, startFadeIn]);

  return (
    <AmbientSoundContext.Provider value={{ playing, ready, toggle }}>
      {children}
      {/* Hidden 1x1 off-screen YouTube IFrame host */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed -left-[9999px] -top-[9999px] h-[1px] w-[1px] overflow-hidden opacity-0"
      >
        <div ref={hostRef} />
      </div>
    </AmbientSoundContext.Provider>
  );
}

export function useAmbientSound() {
  return useContext(AmbientSoundContext);
}

export function AmbientSoundPill() {
  const { playing, toggle } = useAmbientSound();

  return (
    <button
      type="button"
      onClick={toggle}
      aria-pressed={playing}
      aria-label={playing ? 'Mute ambient sound' : 'Play ambient sound'}
      className={`font-mono-tech flex h-9 shrink-0 items-center gap-2 rounded-full px-3.5 text-[11px] font-semibold uppercase tracking-[0.06em] transition-colors duration-200 cursor-pointer ${
        playing
          ? 'bg-[#18181B] text-white shadow-[0_8px_24px_rgba(0,0,0,0.32)] hover:bg-[#222226]'
          : 'bg-[#111111] text-white/85 shadow-[0_8px_24px_rgba(0,0,0,0.22)] hover:bg-[#18181B] hover:text-white'
      }`}
    >
      {playing ? (
        <span className="flex h-3 items-end gap-[2px]" aria-hidden="true">
          <span
            className="w-[2px] rounded-full bg-white eq-bar"
            style={{ height: '65%', animationDuration: '0.9s' }}
          />
          <span
            className="w-[2px] rounded-full bg-white eq-bar"
            style={{ height: '100%', animationDuration: '0.65s' }}
          />
          <span
            className="w-[2px] rounded-full bg-white eq-bar"
            style={{ height: '50%', animationDuration: '1.1s' }}
          />
        </span>
      ) : (
        <VolumeX className="h-3.5 w-3.5 shrink-0" />
      )}
      <span className="hidden sm:inline">{playing ? 'Ambient · On' : 'Sound'}</span>
    </button>
  );
}
