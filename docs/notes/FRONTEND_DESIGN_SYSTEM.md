# SENTINEL — Apple-Style Minimalist Design System

A reusable dark-mode monochrome design system built with **React**, **Tailwind CSS**, **Framer Motion**, **Recharts**, and **React Three Fiber**. Designed for high-density telemetry, digital twins, and industrial/engineering dashboards with calm visual hierarchy and zero visual clutter.

---

## 1. Core Design Principles

1. **Pure Monochrome Foundation:** True `#000000` canvas with `#08080A` elevated surfaces and hairline translucent borders (`white/[0.08]`, `white/[0.06]`).
2. **Semantic Color Restraint:** Color is reserved strictly for live health/state meaning (Emerald, Amber, Red). Navigation, controls, and chrome stay monochrome.
3. **Text-Only Controls:** Avoid decorative icons in navbars, segmented controls, and toolbars. Use crisp typography and pill geometry (`rounded-full`).
4. **Hairlines Over Nested Boxes:** Group related modules into a single unified card separated by `1px` hairline dividers (`border-t` / `lg:border-l border-white/[0.06]`) rather than stacking boxes inside boxes.
5. **Spring-Physics State Transitions:** Active white pills glide smoothly between tabs/options using Framer Motion `layoutId`.
6. **Tabular Precision:** All live numbers use `tabular-nums` + monospace font so values never jitter horizontally when updating.

---

## 2. Base CSS (`src/index.css`)

```css
@import "tailwindcss";

@layer base {
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Inter', sans-serif;
    background-color: #000000;
    color: #F5F5F7;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }

  .font-mono-tech {
    font-family: 'SF Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
    font-variant-numeric: tabular-nums;
  }
}

/* Minimal monochrome scrollbars */
::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}
::-webkit-scrollbar-track {
  background: #000000;
}
::-webkit-scrollbar-thumb {
  background: #27272A;
  border-radius: 9999px;
}
::-webkit-scrollbar-thumb:hover {
  background: #3F3F46;
}
```

---

## 3. Color Tokens

| Role | Token / Value | Usage |
|---|---|---|
| **Page Canvas** | `#000000` | Global background, 3D scene background & fog |
| **Surface (Card)** | `#08080A` | Standard cards, panels, toolbars |
| **Hero Surface** | `bg-gradient-to-b from-[#0D0D10] to-[#08080A]` | Primary focal hero cards (`rounded-3xl`) |
| **Frosted Glass** | `bg-[#08080A]/90 backdrop-blur-xl` | Floating toolbars, top navbar (`backdrop-blur-2xl`), HUD pills |
| **Inset / Input** | `bg-black/60` or `bg-black/40` | Segmented control tracks, form inputs, list rows |
| **Outer Border** | `border-white/[0.08]` | Cards, pill tracks, inputs |
| **Inner Hairline** | `border-white/[0.06]` | Section dividers inside unified cards |
| **Primary Text** | `text-white` (`#FFFFFF` / `#F5F5F7`) | Headings, active labels, hero metrics |
| **Secondary Text** | `text-zinc-300` / `text-zinc-400` | Body copy, inactive pill labels, chart legends |
| **Muted / Eyebrow** | `text-zinc-500` / `text-zinc-600` | Section eyebrows (`01 · ...`), axis ticks, disclaimers |
| **Active Pill / CTA** | `bg-white text-black` | Selected segmented control pill, primary action button |
| **Healthy / Normal** | `#10b981` (`emerald-400`) | Nominal state, >=75% health, low-pass filtered line |
| **Warning / Elevated** | `#f59e0b` (`amber-400`) | Elevated temp, medium urgency, non-normal ML fault |
| **Critical / Fault** | `#ef4444` (`red-400` / `rose-300`) | Fault state, <50% health, active injected faults |

---

## 4. Typography & Visual Hierarchy

- **Page Header:**
  - Title: `text-xl font-semibold tracking-tight text-white`
  - Subtitle: `mt-0.5 text-xs text-zinc-500`
- **Numbered Section Eyebrows:**
  ```tsx
  <div className="text-[11px] font-medium uppercase tracking-widest text-zinc-500">
    01 · Section Name
  </div>
  ```
- **Metric Hierarchy:**
  - **Hero Primary:** `font-mono-tech text-5xl font-semibold tracking-tight tabular-nums`
  - **Card Focal Metric:** `font-mono-tech text-3xl font-semibold tracking-tight tabular-nums text-white`
  - **Secondary KPI:** `font-mono-tech text-2xl font-semibold tracking-tight tabular-nums text-white`
  - **Supporting Label:** `text-[11px] font-medium text-zinc-500`

---

## 5. Layout & Component Patterns

### A. Frosted Top Navbar (`h-[64px]`)
- Sticky top bar: `sticky top-0 z-40 h-[64px] border-b border-white/[0.08] bg-[#08080A]/85 backdrop-blur-2xl`
- **Left:** Tracked wordmark (`text-xs font-semibold tracking-[0.22em] text-white`)
- **Center:** Pill track (`rounded-full border border-white/[0.08] bg-black/60 p-1`) with Framer Motion `layoutId` active white pill
- **Right:** Minimalist text-only action pills (`rounded-full border border-white/[0.08] px-3.5 py-1.5 text-xs`)

### B. Spring Segmented Control (`framer-motion`)
Use this pattern for navbars, unit switchers, shader/camera selectors, and scenario pills:

```tsx
import { motion } from 'framer-motion';

const PILL_SPRING = {
  type: 'spring' as const,
  stiffness: 420,
  damping: 34,
  mass: 0.8,
};

export function SegmentedControl<T extends string>({
  items,
  value,
  onChange,
  layoutId,
}: {
  items: Array<{ id: T; label: string }>;
  value: T;
  onChange: (id: T) => void;
  layoutId: string;
}) {
  return (
    <div className="flex items-center rounded-full border border-white/[0.08] bg-black/60 p-1">
      {items.map((item) => {
        const active = value === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => onChange(item.id)}
            className={`relative rounded-full px-3.5 py-1 text-xs font-medium transition-colors duration-200 ${
              active ? 'text-black' : 'text-zinc-400 hover:text-white'
            }`}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={PILL_SPRING}
                className="absolute inset-0 rounded-full bg-white shadow-sm"
              />
            )}
            <span className="relative z-10">{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}
```

### C. Hero Card + Metric Columns
```tsx
<div className="rounded-3xl border border-white/[0.08] bg-gradient-to-b from-[#0D0D10] to-[#08080A] p-6">
  <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
    {/* Primary Metric + Progress Bar */}
    <div className="space-y-3 lg:min-w-[280px]">
      <div className="flex items-baseline gap-2">
        <span className="font-mono-tech text-5xl font-semibold tracking-tight tabular-nums text-emerald-400">
          98.6
        </span>
        <span className="text-lg font-medium text-zinc-500">%</span>
      </div>
      <div className="h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-white/[0.06]">
        <div className="h-full rounded-full bg-emerald-400 transition-all duration-500" style={{ width: '98.6%' }} />
      </div>
    </div>

    {/* Secondary Metrics separated by hairline */}
    <div className="grid flex-1 grid-cols-2 gap-4 border-t border-white/[0.06] pt-5 sm:grid-cols-4 lg:border-l lg:border-t-0 lg:pl-8 lg:pt-0">
      {/* Repeat metric blocks */}
    </div>
  </div>
</div>
```

### D. Unified Two-Column Intelligence Card
Combine two complementary panels inside a single `rounded-2xl border border-white/[0.08] bg-[#08080A] p-6` container using a responsive hairline divider (`border-t border-white/[0.06] pt-6 lg:border-l lg:border-t-0 lg:pl-8 lg:pt-0`), with `h-[2px]` feature contribution bars (`bg-white/70` on `bg-white/[0.06]`).

### E. Portaled Slide-Over Drawer
Render detail drawers via `createPortal(..., document.body)` with `fixed inset-0 z-50`:
- Backdrop: `bg-black/60 backdrop-blur-sm`
- Panel: `w-full max-w-[420px] border-l border-white/[0.08] bg-[#08080A]/95 backdrop-blur-2xl`

---

## 6. Data Visualization (`Recharts`)

- **Container:** `rounded-2xl border border-white/[0.08] bg-[#08080A] p-5`
- **Grid:** Horizontal hairlines only: `<CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />`
- **Axes:** Hide axis/tick lines (`axisLine={false} tickLine={false}`), muted ticks (`tick={{ fill: '#71717a', fontSize: 10 }}`)
- **Tooltip:**
  ```tsx
  <Tooltip
    contentStyle={{
      backgroundColor: '#09090b',
      borderColor: 'rgba(255,255,255,0.12)',
      borderRadius: '12px',
      fontSize: '11px',
    }}
  />
  ```
- **Lines & Bars:** `isAnimationActive={false}` for live 1 Hz streams; `radius={[3, 3, 0, 0]}` with `fill="#e4e4e7"` on bar charts.

---

## 7. 3D Studio Canvas (`@react-three/fiber` + `@react-three/drei`)

- **Canvas & Backdrop:**
  ```tsx
  <Canvas shadows dpr={[1, 2]} camera={{ position: [5.8, 3.4, 6.5], fov: 40 }}>
    <color attach="background" args={['#000000']} />
    <fog attach="fog" args={['#000000', 13, 28]} />
  ```
- **Studio Softbox Lighting:**
  - `<Environment resolution={256}>` with neutral white/zinc `Lightformer` rects (`#ffffff`, `#e4e4e7`, `#a1a1aa`)
  - `<ambientLight intensity={0.35} />`, key `<directionalLight castShadow intensity={2.4} />`, rim `<directionalLight intensity={1.1} />`
- **Floor:** `<Grid cellColor="#18181b" sectionColor="#27272a" fadeDistance={16} />` + `<ContactShadows opacity={0.75} blur={1.8} />`
- **Procedural PBR Materials:**
  - Frame: `{ color: '#1f2128', metalness: 0.68, roughness: 0.42 }`
  - Steel: `{ color: '#52525b', metalness: 0.85, roughness: 0.28 }`
  - Brushed Aluminum: `{ color: '#d4d4d8', metalness: 0.9, roughness: 0.2 }`
  - Chrome: `{ color: '#f4f4f5', metalness: 0.96, roughness: 0.08 }`
- **3D HTML Labels:** Frosted floating pills (`rounded-full border border-white/15 bg-black/80 px-2.5 py-0.5 text-[10px] font-medium text-zinc-200 backdrop-blur-md`) with a `1.5` (`6px`) semantic status dot.
- **OrbitControls:** `autoRotate={false}` by default with `enableDamping`.
