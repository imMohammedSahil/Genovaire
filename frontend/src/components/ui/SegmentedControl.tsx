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
    <div className="flex items-center rounded-full border border-white/[0.15] bg-black/70 p-1">
      {items.map((item) => {
        const active = value === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => onChange(item.id)}
            className={`relative rounded-full px-3.5 py-1 text-xs font-medium transition-colors duration-200 cursor-pointer ${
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
