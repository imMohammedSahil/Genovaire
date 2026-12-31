import React, { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';

type BunnyPhase = 'idle' | 'open' | 'eating' | 'spitting' | 'cooldown';

interface PeekingBunnyProps {
  isLight: boolean;
}

const MAX_EYE_X = 4.8;
const MAX_EYE_Y = 3.2;
const OPEN_RADIUS = 185;
const EAT_RADIUS = 64;

export const PeekingBunny: React.FC<PeekingBunnyProps> = ({ isLight }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const phaseRef = useRef<BunnyPhase>('idle');
  const timersRef = useRef<number[]>([]);
  const spitDirRef = useRef<number>(1);

  const [phase, setPhase] = useState<BunnyPhase>('idle');
  const [look, setLook] = useState({ x: 0, y: 0, tilt: 0 });
  const [blink, setBlink] = useState(false);
  const [chewTick, setChewTick] = useState(0);
  const [spitKey, setSpitKey] = useState(0);
  const [spitDir, setSpitDir] = useState(1);

  const fg = isLight ? '#111111' : '#ECEFE4';
  const bg = isLight ? '#FAFAF8' : '#000000';

  const setCursorHidden = (hidden: boolean) => {
    if (hidden) {
      document.documentElement.setAttribute('data-bunny-cursor', 'hidden');
    } else {
      document.documentElement.removeAttribute('data-bunny-cursor');
    }
  };

  const setPhaseSync = (next: BunnyPhase) => {
    phaseRef.current = next;
    setPhase(next);
  };

  const clearTimers = () => {
    timersRef.current.forEach((id) => window.clearTimeout(id));
    timersRef.current = [];
  };

  const triggerEatSequence = (dx: number) => {
    clearTimers();
    const dir = dx >= 0 ? -1 : 1;
    spitDirRef.current = dir;
    setSpitDir(dir);
    setPhaseSync('eating');
    setChewTick(0);
    setCursorHidden(true);

    // Rhythmic chewing ticks
    const chewIntervals = [170, 340, 510, 680, 840];
    chewIntervals.forEach((ms, i) => {
      timersRef.current.push(
        window.setTimeout(() => {
          setChewTick(i + 1);
        }, ms)
      );
    });

    // Spit the cursor high into the background, then drop it behind the curved horizon surface
    timersRef.current.push(
      window.setTimeout(() => {
        setPhaseSync('spitting');
        setSpitKey((k) => k + 1);
      }, 980)
    );

    // Once the spat-out cursor disappears behind the arch, restore the normal cursor and wink
    timersRef.current.push(
      window.setTimeout(() => {
        setCursorHidden(false);
        setPhaseSync('cooldown');
      }, 1780)
    );

    // Hold the wink, then return to idle
    timersRef.current.push(
      window.setTimeout(() => {
        setPhaseSync('idle');
      }, 2920)
    );
  };

  // Gentle natural blinking when idle
  useEffect(() => {
    let blinkTimeout: number;
    const scheduleBlink = () => {
      const wait = 2600 + Math.random() * 3200;
      blinkTimeout = window.setTimeout(() => {
        if (phaseRef.current === 'idle') {
          setBlink(true);
          window.setTimeout(() => setBlink(false), 120);
        }
        scheduleBlink();
      }, wait);
    };
    scheduleBlink();
    return () => window.clearTimeout(blinkTimeout);
  }, []);

  // Global cursor tracking for eyes, head turn, mouth open, and eat/spit sequence
  useEffect(() => {
    const handleMove = (e: MouseEvent) => {
      const el = svgRef.current;
      if (!el) return;

      const rect = el.getBoundingClientRect();
      // Mouth / face center in viewport coordinates
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.72;
      const dx = e.clientX - cx;
      const dy = e.clientY - cy;
      const dist = Math.hypot(dx, dy);

      // Normalize look direction with smooth distance falloff
      const norm = Math.max(dist, 1);
      const strength = Math.min(dist / 220, 1);
      const lookX = (dx / norm) * MAX_EYE_X * strength;
      const lookY = (dy / norm) * MAX_EYE_Y * strength;
      const tilt = Math.max(-7, Math.min(7, (dx / 180) * 7));

      setLook({ x: lookX, y: lookY, tilt });

      const current = phaseRef.current;
      if (current === 'eating' || current === 'spitting' || current === 'cooldown') {
        return;
      }

      if (dist < EAT_RADIUS) {
        triggerEatSequence(dx);
      } else if (dist < OPEN_RADIUS) {
        if (current !== 'open') setPhaseSync('open');
      } else {
        if (current !== 'idle') setPhaseSync('idle');
      }
    };

    const handleLeave = () => {
      setLook({ x: 0, y: 0, tilt: 0 });
      if (phaseRef.current === 'open') setPhaseSync('idle');
    };

    window.addEventListener('mousemove', handleMove, { passive: true });
    document.addEventListener('mouseleave', handleLeave);

    return () => {
      window.removeEventListener('mousemove', handleMove);
      document.removeEventListener('mouseleave', handleLeave);
      clearTimers();
      setCursorHidden(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isEating = phase === 'eating';
  const isSpitting = phase === 'spitting';
  const isSmiling = phase === 'cooldown';
  const isOpen = phase === 'open';
  const isChewClosed = isEating && chewTick % 2 === 1;

  // Head / ear subtle motion driven by cursor, chewing & happy bounce
  const headX = isEating ? Math.sin(chewTick * 1.9) * 2.2 : isSmiling ? 0 : look.x * 0.75;
  const headY = isEating
    ? chewTick % 2 === 0
      ? -1.5
      : 2.2
    : isSpitting
      ? -4
      : isSmiling
        ? -2
        : isOpen
          ? -2.5
          : look.y * 0.45;
  const headRotate = isEating
    ? Math.sin(chewTick * 2.1) * 4.5
    : isSpitting
      ? spitDir * -8
      : isSmiling
        ? 0
        : look.tilt;

  const earBounce = isOpen
    ? -6
    : isEating
      ? chewTick % 2 === 0
        ? -5
        : 4
      : isSpitting
        ? -10
        : isSmiling
          ? -4
          : 0;

  // Smooth parabolic flight curve (constant horizontal speed + true gravity arc)
  const spitSteps = 25;
  const spitTimes = Array.from({ length: spitSteps }, (_, i) => i / (spitSteps - 1));
  const spitX = spitTimes.map((t) => -10 + spitDir * 295 * t);
  const spitY = spitTimes.map((t) => -4 - 690 * t + 770 * t * t);
  const spitScale = spitTimes.map((t) => 0.55 + 0.58 * Math.sin(Math.min(1, t * 1.15) * Math.PI * 0.5) - 0.14 * t);
  const spitRotate = spitTimes.map((t) => spitDir * 440 * t);
  const spitZIndex = spitTimes.map((t) => (t < 0.25 ? 20 : 1));

  return (
    <>
      {/* Global cursor-hide rule active only after the bunny swallows your cursor */}
      <style>{`
        [data-bunny-cursor="hidden"],
        [data-bunny-cursor="hidden"] * {
          cursor: none !important;
        }
      `}</style>

      <svg
        ref={svgRef}
        viewBox="0 0 240 170"
        className="pointer-events-none absolute bottom-[-4px] left-1/2 z-10 h-[112px] w-[158px] -translate-x-1/2 overflow-visible sm:bottom-[-6px] sm:h-[140px] sm:w-[198px]"
      >
      <defs>
        {/* Clips the bunny slightly inside the burrow so the solid bottom rim always shows */}
        <clipPath id="bunny-burrow-clip">
          <path d="M-40,-120 H280 V144 H186 A66,9 0 0,1 54,144 H-40 Z" />
        </clipPath>
      </defs>

      {/* Burrow hole stays anchored on the arch */}
      <ellipse cx="120" cy="144" rx="66" ry="14" fill={bg} />

      {/* Animated head + ears group clipped to the burrow opening */}
      <g clipPath="url(#bunny-burrow-clip)">
      <motion.g
        animate={{
          x: headX,
          y: headY,
          rotate: headRotate,
          scaleY: isEating && isChewClosed ? 0.96 : 1,
          scaleX: isEating && isChewClosed ? 1.05 : 1,
        }}
        transition={{
          type: 'spring',
          stiffness: isEating ? 380 : 190,
          damping: isEating ? 14 : 20,
          mass: 0.5,
        }}
        style={{ transformBox: 'view-box', transformOrigin: '120px 146px' }}
      >
        {/* Left ear (slightly plumper, softer bunny shape) */}
        <motion.g
          animate={{ rotate: earBounce }}
          transition={{ type: 'spring', stiffness: 260, damping: 16 }}
          style={{ transformBox: 'view-box', transformOrigin: '101px 102px' }}
        >
          <g transform="translate(101 102) rotate(-13)">
            <path
              d="M-13.5,8 C-18.5,-18 -19,-54 -11.5,-72 C-6,-84.5 6,-84.5 11.5,-72 C19,-54 18.5,-18 13.5,8 Z"
              fill={fg}
              stroke={bg}
              strokeWidth="3"
              strokeLinejoin="round"
            />
            <path
              d="M-7.2,-2 C-10.5,-21 -10.5,-48 -6,-60 C-3,-68 3,-68 6,-60 C10.5,-48 10.5,-21 7.2,-2 Z"
              fill={bg}
            />
          </g>
        </motion.g>

        {/* Right ear (exact mirror around x=120) */}
        <g transform="translate(240 0) scale(-1 1)">
          <motion.g
            animate={{ rotate: earBounce }}
            transition={{ type: 'spring', stiffness: 260, damping: 16 }}
            style={{ transformBox: 'view-box', transformOrigin: '101px 102px' }}
          >
            <g transform="translate(101 102) rotate(-13)">
              <path
                d="M-13.5,8 C-18.5,-18 -19,-54 -11.5,-72 C-6,-84.5 6,-84.5 11.5,-72 C19,-54 18.5,-18 13.5,8 Z"
                fill={fg}
                stroke={bg}
                strokeWidth="3"
                strokeLinejoin="round"
              />
              <path
                d="M-7.2,-2 C-10.5,-21 -10.5,-48 -6,-60 C-3,-68 3,-68 6,-60 C10.5,-48 10.5,-21 7.2,-2 Z"
                fill={bg}
              />
            </g>
          </motion.g>
        </g>

        {/* Chubby rounded bunny head (extends deep inside so the bottom edge is never visible) */}
        <path
          d="M73,195 L73,146 C71,124 78,106 93,98 C101,93.5 110.5,91.5 120,91.5 C129.5,91.5 139,93.5 147,98 C162,106 169,124 167,146 L167,195 Z"
          fill={fg}
          stroke={bg}
          strokeWidth="4"
          strokeLinejoin="round"
        />

        {/* Eyes + bright sparkle catchlights (turn into happy ^ ^ arcs when smiling after spit) */}
        <motion.g
          animate={{
            x: isEating || isSmiling ? 0 : look.x,
            y: isEating ? -1 : isSmiling ? -0.5 : look.y * 0.8,
          }}
          transition={{ type: 'spring', stiffness: 320, damping: 22 }}
        >
          {isSmiling ? (
            <>
              {/* Left eye stays open and sparkly */}
              <ellipse
                cx="101"
                cy="118.5"
                rx="5.4"
                ry="6.4"
                transform="rotate(-6 101 118.5)"
                fill={bg}
              />
              <circle cx="99.4" cy="116" r="1.9" fill={fg} />
              {/* Right eye winks */}
              <path
                d="M132.5,120.5 Q139,112 145.5,120.5"
                fill="none"
                stroke={bg}
                strokeWidth="3.2"
                strokeLinecap="round"
              />
            </>
          ) : (
            <>
              {/* Left eye */}
              <motion.ellipse
                cx="101"
                cy="118.5"
                rx="5.4"
                ry={blink || isEating ? 1.5 : isSpitting ? 5.2 : 6.4}
                transform="rotate(-6 101 118.5)"
                fill={bg}
                transition={{ duration: 0.08 }}
              />
              {!blink && !isEating && (
                <circle cx="99.4" cy="116" r="1.9" fill={fg} />
              )}

              {/* Right eye */}
              <motion.ellipse
                cx="139"
                cy="118.5"
                rx="5.4"
                ry={blink || isEating ? 1.5 : isSpitting ? 5.2 : 6.4}
                transform="rotate(6 139 118.5)"
                fill={bg}
                transition={{ duration: 0.08 }}
              />
              {!blink && !isEating && (
                <circle cx="137.4" cy="116" r="1.9" fill={fg} />
              )}
            </>
          )}
        </motion.g>

        {/* Minimal cute whiskers */}
        <motion.g
          fill="none"
          stroke={bg}
          strokeWidth="1.9"
          strokeLinecap="round"
          opacity={0.7}
          animate={{
            x: look.x * 0.35,
            y: isEating ? (chewTick % 2 === 0 ? -0.5 : 0.8) : look.y * 0.25,
          }}
          transition={{ type: 'spring', stiffness: 300, damping: 22 }}
        >
          <path d="M97,128 Q92,127 87.5,126" />
          <path d="M97,131.5 Q92,132 87.5,133.5" />
          <path d="M143,128 Q148,127 152.5,126" />
          <path d="M143,131.5 Q148,132 152.5,133.5" />
        </motion.g>

        {/* Soft rounded bunny heart/triangle nose */}
        <motion.g
          transform="translate(120 127.5)"
          animate={{
            x: look.x * 0.5,
            y: isEating ? (chewTick % 2 === 0 ? -1 : 1) : look.y * 0.35,
          }}
          transition={{ type: 'spring', stiffness: 320, damping: 22 }}
        >
          <path
            d="M-4.6,-2 C-4.6,-3.4 4.6,-3.4 4.6,-2 C4.6,0.6 1.6,2.8 0,2.8 C-1.6,2.8 -4.6,0.6 -4.6,-2 Z"
            fill={bg}
          />
        </motion.g>

        {/* Cute idle bunny "w" smile (hides when opening mouth / eating / spitting) */}
        <motion.path
          d="M111.5,134 Q115.7,138 120,133.2 Q124.3,138 128.5,134"
          fill="none"
          stroke={bg}
          strokeWidth="2.3"
          strokeLinecap="round"
          strokeLinejoin="round"
          initial={false}
          animate={{
            x: isSmiling ? 0 : look.x * 0.45,
            y: isSmiling ? 0 : look.y * 0.35,
            opacity: isOpen || isSpitting || isEating ? 0 : 1,
          }}
          transition={{ duration: 0.14 }}
        />

        {/* Dynamic mouth with cute tiny bunny teeth when open */}
        <motion.g
          initial={false}
          animate={{
            x: look.x * 0.45,
            y: isEating ? (chewTick % 2 === 0 ? -0.5 : 0.5) : look.y * 0.35,
            opacity: isOpen || isSpitting || isEating ? 1 : 0,
          }}
          transition={{ type: 'spring', stiffness: 420, damping: 22 }}
        >
          <motion.ellipse
            cx="120"
            cy="141.5"
            fill={bg}
            initial={false}
            animate={{
              rx: isOpen ? 10.5 : isSpitting ? 8.5 : isEating ? (isChewClosed ? 6.5 : 3) : 0,
              ry: isOpen ? 6.6 : isSpitting ? 5.8 : isEating ? (isChewClosed ? 2.4 : 1) : 0,
            }}
            transition={{ type: 'spring', stiffness: 420, damping: 22 }}
          />
          {(isOpen || isSpitting) && (
            <g fill={fg}>
              <rect x="116.8" y="135.2" width="2.8" height="3.2" rx="0.9" />
              <rect x="120.4" y="135.2" width="2.8" height="3.2" rx="0.9" />
            </g>
          )}
        </motion.g>
      </motion.g>
      </g>
    </svg>

    {/* Flying spat-out cursor pops out of the mouth, arcs high, then falls behind the curved surface */}
    {isSpitting && (
      <motion.svg
        key={spitKey}
        viewBox="0 0 24 28"
        className="pointer-events-none absolute bottom-[22px] left-1/2 h-6 w-5 overflow-visible"
        initial={{
          x: -10,
          y: -4,
          scale: 0.55,
          rotate: 0,
          zIndex: 20,
        }}
        animate={{
          x: spitX,
          y: spitY,
          scale: spitScale,
          rotate: spitRotate,
          zIndex: spitZIndex,
        }}
        transition={{
          duration: 0.8,
          times: spitTimes,
          ease: 'linear',
        }}
        style={{ transformOrigin: '10px 12px' }}
      >
        <path
          d="M0,0 L0,20 L5.2,15.2 L9,23.5 L12.2,22 L8.5,13.6 L15,13.2 Z"
          fill="#FFFFFF"
          stroke="#111111"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
      </motion.svg>
    )}
    </>
  );
};
