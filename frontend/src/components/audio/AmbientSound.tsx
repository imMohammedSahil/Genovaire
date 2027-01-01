import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { VolumeX } from 'lucide-react';

const YOUTUBE_VIDEO_ID = 'xpZgtFhDbss';
const START_SECONDS = 14;
const TARGET_VOLUME = 34; // 0-100 YouTube scale
const FADE_IN_MS = 1600;
const LOOP_FADE_MS = 900;
const LOOP_LEAD_SECONDS = 2.6; // Seek slightly before the end to avoid dead silence / rebuffer gap
const BUFFER_WATCHDOG_MS = 6000;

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
        BUFFERING: number;
      };
    };
    onYouTubeIframeAPIReady?: () => void;
  }
}

interface YTPlayer {
  playVideo: () => void;
  pauseVideo: () => void;
  seekTo: (seconds: number, allowSeekAhead?: boolean) => void;
  getCurrentTime?: () => number;
  getDuration?: () => number;
  setVolume: (volume: number) => void;
  getVolume?: () => number;
  unMute: () => void;
  destroy: () => void;
}

function CursorSoundHint() {
  const pillRef = useRef<HTMLDivElement | null>(null);
  const posRef = useRef({ x: -9999, y: -9999 });
  const targetRef = useRef({ x: -9999, y: -9999 });
  const visibleRef = useRef(false);

  useEffect(() => {
    let rafId = 0;

    const onMouseMove = (e: MouseEvent) => {
      const el = pillRef.current;
      const w = el?.offsetWidth || 210;
      const h = el?.offsetHeight || 34;
      const tx = Math.max(12, Math.min(window.innerWidth - w - 12, e.clientX + 18));
      const ty = Math.max(12, Math.min(window.innerHeight - h - 12, e.clientY + 18));
      targetRef.current.x = tx;
      targetRef.current.y = ty;

      if (!visibleRef.current) {
        visibleRef.current = true;
        posRef.current.x = tx;
        posRef.current.y = ty;
        if (el) {
          el.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
          el.style.opacity = '1';
        }
      }
    };

    const loop = () => {
      rafId = requestAnimationFrame(loop);
      if (!visibleRef.current || !pillRef.current) return;
      posRef.current.x += (targetRef.current.x - posRef.current.x) * 0.18;
      posRef.current.y += (targetRef.current.y - posRef.current.y) * 0.18;
      pillRef.current.style.transform = `translate3d(${posRef.current.x.toFixed(1)}px, ${posRef.current.y.toFixed(1)}px, 0)`;
    };

    window.addEventListener('mousemove', onMouseMove, { passive: true });
    rafId = requestAnimationFrame(loop);

    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div
      ref={pillRef}
      aria-hidden="true"
      className="cursor-sound-pill pointer-events-none fixed left-0 top-0 z-[999999] flex select-none items-center gap-2 rounded-full border border-white/[0.16] bg-[#111111] px-[15px] py-[8px] font-sans text-[10.5px] font-bold uppercase tracking-[0.08em] text-[#F4F3EE] whitespace-nowrap shadow-[0_12px_30px_rgba(0,0,0,0.32)]"
      style={{
        opacity: 0,
        transform: 'translate3d(-9999px, -9999px, 0)',
        willChange: 'transform, opacity',
        transition: 'opacity 0.28s cubic-bezier(0.16, 1, 0.3, 1)',
      }}
    >
      <span className="cursor-sound-dot h-[7px] w-[7px] rounded-full bg-[#ECEFE4]" />
      <span>CLICK — TO ENABLE MUSIC</span>
    </div>
  );
}

export function AmbientSoundProvider({ children }: { children: React.ReactNode }) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const playerRef = useRef<YTPlayer | null>(null);
  const fadeRafRef = useRef<number | null>(null);
  const watchdogRef = useRef<number | null>(null);
  const loopPollRef = useRef<number | null>(null);
  const isLoopingRef = useRef(false);
  const pendingPlayRef = useRef(false);
  const hasStartedRef = useRef(false);
  const mountedRef = useRef(true);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);
  const [hasInteracted, setHasInteracted] = useState(false);

  const clearLoopPoll = useCallback(() => {
    if (loopPollRef.current !== null) {
      window.clearInterval(loopPollRef.current);
      loopPollRef.current = null;
    }
  }, []);

  const clearWatchdog = useCallback(() => {
    if (watchdogRef.current !== null) {
      window.clearTimeout(watchdogRef.current);
      watchdogRef.current = null;
    }
  }, []);

  const cancelFade = useCallback(() => {
    if (fadeRafRef.current !== null) {
      cancelAnimationFrame(fadeRafRef.current);
      fadeRafRef.current = null;
    }
  }, []);

  const startFadeTo = useCallback(
    (player: YTPlayer, fromVol: number, toVol: number, durationMs: number, onDone?: () => void) => {
      cancelFade();
      const start = performance.now();

      const step = (now: number) => {
        if (!mountedRef.current) {
          cancelFade();
          return;
        }
        const progress = Math.min(1, (now - start) / durationMs);
        const eased = 1 - Math.pow(1 - progress, 2);
        const nextVol = Math.round(fromVol + (toVol - fromVol) * eased);
        try {
          player.setVolume(nextVol);
        } catch {
          cancelFade();
          return;
        }
        if (progress < 1) {
          fadeRafRef.current = requestAnimationFrame(step);
        } else {
          fadeRafRef.current = null;
          onDone?.();
        }
      };
      fadeRafRef.current = requestAnimationFrame(step);
    },
    [cancelFade]
  );

  const startFadeIn = useCallback(
    (player: YTPlayer) => {
      try {
        player.unMute?.();
        player.setVolume(0);
      } catch {
        // Ignore if player isn't ready for volume calls yet
      }
      startFadeTo(player, 0, TARGET_VOLUME, FADE_IN_MS);
    },
    [startFadeTo]
  );

  const startLoopPoll = useCallback(
    (player: YTPlayer) => {
      clearLoopPoll();
      loopPollRef.current = window.setInterval(() => {
        if (!mountedRef.current || isLoopingRef.current) return;
        try {
          const duration = player.getDuration?.() ?? 0;
          const current = player.getCurrentTime?.() ?? 0;
          if (duration > START_SECONDS + 10 && duration - current <= LOOP_LEAD_SECONDS) {
            isLoopingRef.current = true;
            const curVol = player.getVolume?.() ?? TARGET_VOLUME;
            startFadeTo(player, curVol, 0, LOOP_FADE_MS, () => {
              if (!mountedRef.current) return;
              try {
                player.seekTo(START_SECONDS, true);
                player.playVideo();
                startFadeTo(player, 0, TARGET_VOLUME, LOOP_FADE_MS);
              } catch {
                // Fallback to ENDED handler
              } finally {
                window.setTimeout(() => {
                  isLoopingRef.current = false;
                }, 1200);
              }
            });
          }
        } catch {
          // Ignore transient player polling errors
        }
      }, 250);
    },
    [clearLoopPoll, startFadeTo]
  );

  const playOrResume = useCallback(
    (player: YTPlayer) => {
      try {
        if (!hasStartedRef.current) {
          player.seekTo(START_SECONDS, true);
          hasStartedRef.current = true;
        }
        player.playVideo();
        startFadeIn(player);
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    },
    [startFadeIn]
  );

  const initPlayer = useCallback(() => {
    if (!hostRef.current || !window.YT?.Player || playerRef.current) return;
    playerRef.current = new window.YT.Player(hostRef.current, {
      height: 2,
      width: 2,
      videoId: YOUTUBE_VIDEO_ID,
      playerVars: {
        autoplay: 0,
        controls: 0,
        disablekb: 1,
        fs: 0,
        loop: 1,
        playlist: YOUTUBE_VIDEO_ID,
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
              playOrResume(e.target);
            }
          } catch {
            // Allow manual retry on next click
          }
        },
        onStateChange: (e) => {
          const YTState = window.YT?.PlayerState;
          if (!YTState) return;
          if (e.data === YTState.ENDED) {
            clearWatchdog();
            isLoopingRef.current = false;
            try {
              e.target.seekTo(START_SECONDS, true);
              e.target.playVideo();
              startFadeTo(e.target, 0, TARGET_VOLUME, LOOP_FADE_MS);
            } catch {
              setPlaying(false);
            }
          } else if (e.data === YTState.PLAYING) {
            clearWatchdog();
            setPlaying(true);
            startLoopPoll(e.target);
          } else if (e.data === YTState.PAUSED) {
            clearWatchdog();
            clearLoopPoll();
            isLoopingRef.current = false;
            setPlaying(false);
          } else if (e.data === YTState.BUFFERING) {
            clearWatchdog();
            watchdogRef.current = window.setTimeout(() => {
              try {
                if (!hasStartedRef.current) {
                  e.target.seekTo(START_SECONDS, true);
                }
                e.target.playVideo();
              } catch {
                setPlaying(false);
              }
            }, BUFFER_WATCHDOG_MS);
          }
        },
        onError: () => {
          clearWatchdog();
          clearLoopPoll();
          cancelFade();
          isLoopingRef.current = false;
          pendingPlayRef.current = false;
          setPlaying(false);
        },
      },
    });
  }, [cancelFade, clearLoopPoll, clearWatchdog, playOrResume, startFadeTo, startLoopPoll]);

  useEffect(() => {
    mountedRef.current = true;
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
      mountedRef.current = false;
      clearWatchdog();
      clearLoopPoll();
      cancelFade();
      try {
        playerRef.current?.destroy();
      } catch {
        // Ignore teardown errors
      }
      playerRef.current = null;
    };
  }, [cancelFade, clearWatchdog, initPlayer]);

  // One-time global click dismisses the cursor pill and auto-starts music
  useEffect(() => {
    if (hasInteracted) return;
    const onFirstClick = (e: MouseEvent) => {
      setHasInteracted(true);
      const target = e.target as HTMLElement | null;
      if (target?.closest('[data-ambient-sound-pill]')) return;

      const player = playerRef.current;
      if (player && ready) {
        playOrResume(player);
      } else {
        pendingPlayRef.current = true;
      }
    };

    window.addEventListener('click', onFirstClick, { once: true });
    return () => window.removeEventListener('click', onFirstClick);
  }, [hasInteracted, playOrResume, ready]);

  const toggle = useCallback(() => {
    setHasInteracted(true);
    const player = playerRef.current;
    if (!player || !ready) {
      pendingPlayRef.current = !pendingPlayRef.current;
      return;
    }

    if (playing) {
      clearWatchdog();
      clearLoopPoll();
      cancelFade();
      isLoopingRef.current = false;
      try {
        player.pauseVideo();
      } catch {
        // Ignore pause errors
      }
      setPlaying(false);
    } else {
      playOrResume(player);
    }
  }, [cancelFade, clearLoopPoll, clearWatchdog, playOrResume, playing, ready]);

  return (
    <AmbientSoundContext.Provider value={{ playing, ready, toggle }}>
      {children}
      {!hasInteracted && <CursorSoundHint />}
      {/* In-viewport 2x2px near-transparent YouTube player so browsers don't throttle it */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed bottom-0 right-0 h-[2px] w-[2px] overflow-hidden opacity-[0.001]"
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
      data-ambient-sound-pill="true"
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
