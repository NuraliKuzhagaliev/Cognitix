/** Cognitix mark: three overlapping rounded squares in warm orange tones, transparent background. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden focusable="false" style={{ flex: "none" }}>
      <defs>
        <filter id="cgx-glow" x="-30%" y="-30%" width="160%" height="160%">
          <feDropShadow dx="0" dy="2" stdDeviation="2.2" floodColor="#ff7a33" floodOpacity="0.45" />
        </filter>
      </defs>
      <g filter="url(#cgx-glow)">
        <rect x="31" y="6" width="27" height="27" rx="7" fill="#ff6f2e" />
        <rect x="6" y="27" width="27" height="27" rx="7" fill="#ff9457" />
        <rect x="24" y="36" width="26" height="24" rx="7" fill="#ffd3b0" />
      </g>
    </svg>
  );
}
