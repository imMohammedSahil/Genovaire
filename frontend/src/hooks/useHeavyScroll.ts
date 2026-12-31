import { useEffect, useRef } from 'react';
import gsap from 'gsap';

const MAX_WHEEL_STEP = 110; // Fixed cap per wheel tick -> prevents runaway acceleration
const MAX_LEAD = 240;       // Max distance target may lead current scroll -> heavy, consistent feel
const WHEEL_MULT = 0.62;    // Slow, weighted travel per scroll notch
const DAMPING = 4.2;        // Lower = heavier & slower glide (frame-rate independent)

function canScrollInternally(el: HTMLElement | null, deltaY: number): boolean {
  let node = el;
  while (node && node !== document.body && node !== document.documentElement) {
    if (node.dataset && node.dataset.noHeavyScroll !== undefined) return true;
    const style = window.getComputedStyle(node);
    const overflowY = style.overflowY;
    if (
      (overflowY === 'auto' || overflowY === 'scroll') &&
      node.scrollHeight > node.clientHeight + 2
    ) {
      const atTop = node.scrollTop <= 0;
      const atBottom = node.scrollTop + node.clientHeight >= node.scrollHeight - 2;
      if ((deltaY < 0 && !atTop) || (deltaY > 0 && !atBottom)) {
        return true;
      }
    }
    node = node.parentElement;
  }
  return false;
}

/**
 * Global GSAP ticker-driven heavy smooth scroll.
 * - Consistent capped speed (no wheel acceleration spikes).
 * - Preserves wheel zoom on <canvas> (3D Organ Mapper), fullscreen views, and inner scroll containers.
 */
export function useHeavyScroll(resetKey: string) {
  const targetYRef = useRef(0);
  const currentYRef = useRef(0);
  const activeRef = useRef(false);

  // Reset cleanly on view/tab changes so momentum never drags into a new page
  useEffect(() => {
    targetYRef.current = 0;
    currentYRef.current = 0;
    activeRef.current = false;
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [resetKey]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const prefersReduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    currentYRef.current = window.scrollY;
    targetYRef.current = window.scrollY;

    gsap.ticker.lagSmoothing(0);

    const getMaxScroll = () =>
      Math.max(0, document.documentElement.scrollHeight - window.innerHeight);

    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) return;
      if (document.fullscreenElement) return;

      const target = e.target as HTMLElement | null;
      if (!target) return;
      const tag = target.tagName;
      if (tag === 'CANVAS' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'INPUT') return;
      if (target.closest('canvas, [data-no-heavy-scroll]')) return;

      // Normalize wheel delta (line/page -> px)
      let delta = e.deltaY;
      if (e.deltaMode === 1) delta *= 32;
      else if (e.deltaMode === 2) delta *= window.innerHeight * 0.85;

      if (Math.abs(delta) < 0.5) return;
      if (canScrollInternally(target, delta)) return;

      e.preventDefault();

      // Consistent, heavy, capped impulse (no wild acceleration)
      const clampedStep = Math.max(-MAX_WHEEL_STEP, Math.min(MAX_WHEEL_STEP, delta * WHEEL_MULT));
      const maxScroll = getMaxScroll();

      if (!activeRef.current) {
        currentYRef.current = window.scrollY;
        targetYRef.current = window.scrollY;
      }

      const nextTarget = targetYRef.current + clampedStep;
      const boundedLead = Math.max(
        currentYRef.current - MAX_LEAD,
        Math.min(currentYRef.current + MAX_LEAD, nextTarget)
      );
      targetYRef.current = Math.max(0, Math.min(maxScroll, boundedLead));
      activeRef.current = true;
    };

    const onNativeScroll = () => {
      // Sync if the user drags the native scrollbar or uses keyboard navigation
      if (!activeRef.current) {
        currentYRef.current = window.scrollY;
        targetYRef.current = window.scrollY;
      }
    };

    const tick = (_time: number, deltaMs: number) => {
      if (!activeRef.current) return;

      const dt = Math.min(0.05, Math.max(0.001, deltaMs / 1000));
      const maxScroll = getMaxScroll();
      if (targetYRef.current > maxScroll) targetYRef.current = maxScroll;

      const diff = targetYRef.current - currentYRef.current;
      if (Math.abs(diff) < 0.35) {
        currentYRef.current = targetYRef.current;
        window.scrollTo({ top: currentYRef.current, behavior: 'auto' });
        activeRef.current = false;
        return;
      }

      const factor = 1 - Math.exp(-DAMPING * dt);
      currentYRef.current += diff * factor;
      window.scrollTo({ top: currentYRef.current, behavior: 'auto' });
    };

    window.addEventListener('wheel', onWheel, { passive: false });
    window.addEventListener('scroll', onNativeScroll, { passive: true });
    gsap.ticker.add(tick);

    return () => {
      window.removeEventListener('wheel', onWheel);
      window.removeEventListener('scroll', onNativeScroll);
      gsap.ticker.remove(tick);
    };
  }, []);
}
